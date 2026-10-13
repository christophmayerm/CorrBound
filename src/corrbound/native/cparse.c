/* cparse.c -- native (C) SQL parser for the restricted CorrBound grammar
 * (SELECT ... FROM t [AS] a, ... WHERE conj. of equi-joins and col OP literal).
 * DATE literals are encoded as wall-clock epoch seconds (see coerce_value).
 *
 * Reproduces the Python sqlparse-based parser (checked by parity_check.py) plus the
 * JoinGraph post-processing:
 *   - strip to FROM..WHERE (substring find of FROM/WHERE, case-insensitive)
 *   - FROM: comma-separated "table [AS] alias" (UPPERCASE table+alias)
 *   - WHERE: conjunction split on \bAND\b (case-insensitive)
 *   - each comparison: OP in {<=,>=,=,<,>} (2-char first); LHS = alias.col;
 *     RHS is a JOIN iff it has '.' and is not numeric, else a LOCAL predicate
 *   - build_predicate type coercion (int->int|str fallback, str->strip quotes,
 *     date->local-time epoch); inequalities on the same col are MERGED
 *   - union-find transitive closure over join columns -> join_pool_map
 *   - pk-fk annotation over the closed (complete-per-pool) edge set
 *
 * Tokenization is QUOTE-AWARE (AND / comma / the
 * operator chars are never matched inside '...' or "..." string literals).
 *
 * Schema (relations/columns/types + fk_pk_joins_dict) is read from the v2
 * stat_index.bin blob's schema section, so the parser needs no schema JSON.
 */
#define _GNU_SOURCE          /* strptime, mmap, MAP_PRIVATE */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "cparse.h"

/* ---- header field order (must match blob_format._HDR_FIELDS, v2) ---- */
enum {
    H_MAGIC = 0, H_VERSION, H_PMAX, H_NRAW,
    H_STRPOOL_OFF, H_STRPOOL_COUNT,
    H_BLOCKDIR_OFF, H_BLOCKDIR_COUNT,
    H_ROWS_OFF, H_ROWS_COUNT, H_ROW_STRIDE,
    H_MCVDIR_OFF, H_MCVDIR_COUNT,
    H_MCV_INT_OFF, H_MCV_INT_COUNT,
    H_MCV_STR_OFF, H_MCV_STR_COUNT,
    H_MCV_STRPOOL_OFF, H_MCV_STRPOOL_BYTES,
    H_HISTDIR_OFF, H_HISTDIR_COUNT,
    H_HIST_OFF, H_HIST_COUNT,
    H_RELDIR_OFF, H_RELDIR_COUNT,
    H_RELCOL_OFF, H_RELCOL_COUNT,
    H_FKDIR_OFF, H_FKDIR_COUNT,
    H_FKITEM_OFF, H_FKITEM_COUNT,
    H_NFIELDS
};
#define MAGIC 0x53544158ull

/* type codes (match blob_format.TYPE_CODE) */
#define TYPE_INT 0
#define TYPE_STR 1
#define TYPE_DATE 2

/* value kinds */
#define VK_INT 0
#define VK_STR 1
#define VK_FLOAT 2

typedef struct __attribute__((packed)) { int32_t rel_sid, n_cols, col_off; } reldir_t;
typedef struct __attribute__((packed)) { int32_t col_sid, type_code; } relcol_t;
typedef struct __attribute__((packed)) { int32_t rel_sid, n_items, item_off; } fkdir_t;
typedef struct __attribute__((packed)) { int32_t pk_rel_sid, fk_sid, pk_sid; } fkitem_t;

typedef struct {
    void   *map;
    size_t  map_len;
    /* strpool (sorted) */
    char  **strv;
    uint32_t *strlen_;
    uint64_t str_count;
    /* schema */
    const reldir_t *reldir; uint64_t reldir_count;
    const relcol_t *relcol; uint64_t relcol_count;
    const fkdir_t  *fkdir;  uint64_t fkdir_count;
    const fkitem_t *fkitem; uint64_t fkitem_count;
    char errbuf[512];
    void *parse_cache;       /* CorrBound port: one reusable parse_t (~1 MB) per ctx, so a */
    int   parse_cache_busy;  /* parse does not calloc+page-fault a fresh one every call  */
} cparse_ctx_t;

/* ---- caps (exceed every STATS/JOBlight query) ---- */
#define MAX_VERT   64
#define MAX_EQ     64
#define MAX_INEQ   64
#define MAX_JC     64
#define MAX_PKFK   64
#define MAX_NODES  1024
#define MAX_POOL   1024

typedef struct {
    char  *col;        /* uppercase */
    int    kind;       /* VK_* */
    long   ival;
    double dval;
    char  *sval;       /* VK_STR only, owned */
    int    type_code;
} eq_t;

typedef struct {
    char  *col;        /* uppercase */
    int    kind;
    int    type_code;
    int    has_left;  long left_ival;  double left_dval;  char *left_sval;  int left_incl;
    int    has_right; long right_ival; double right_dval; char *right_sval; int right_incl;
} ineq_t;

typedef struct {
    char *alias;       /* uppercase, owned */
    char *relation;    /* uppercase, owned */
    int   relation_id;
    int32_t rel_sid;
    eq_t   eqs[MAX_EQ];   int n_eq;
    ineq_t ineqs[MAX_INEQ]; int n_ineq;
    char  *join_cols[MAX_JC]; int n_jc;    /* owned uppercase strings */
    char  *pk_alias[MAX_PKFK];
    char  *pk_fk[MAX_PKFK];
    char  *pk_pk[MAX_PKFK];
    int    n_pkfk;
} vertex_t;

typedef struct {
    int   vidx;        /* vertex index */
    char *col;         /* pointer into vertex.join_cols */
} node_t;

typedef struct {
    char   *alias;     /* vertex alias (borrowed) */
    char   *col;       /* join col (borrowed) */
    int     vidx;
    int32_t rel_sid;
    int32_t col_sid;
    int     pool_id;
} pool_ent_t;

typedef struct {
    cparse_ctx_t *ctx;
    vertex_t verts[MAX_VERT]; int n_vert;
    /* union-find over nodes */
    node_t nodes[MAX_NODES]; int n_nodes;
    int    parent[MAX_NODES];
    /* pool entries (join_pool_map) */
    pool_ent_t pool[MAX_POOL]; int n_pool;
} parse_t;

/* -------------------------------------------------------------------------- */
/* lexicographic byte compare, shorter-is-less (== Python str / utf-8 order). */
static int str_cmp(const char *a, size_t la, const char *b, size_t lb) {
    size_t n = la < lb ? la : lb;
    int c = memcmp(a, b, n);
    if (c) return c < 0 ? -1 : 1;
    if (la < lb) return -1;
    if (la > lb) return 1;
    return 0;
}

static int32_t str2sid(const cparse_ctx_t *h, const char *s, size_t len) {
    int64_t lo = 0, hi = (int64_t)h->str_count - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int c = str_cmp(s, len, h->strv[mid], h->strlen_[mid]);
        if (c == 0) return (int32_t)mid;
        if (c < 0) hi = mid - 1; else lo = mid + 1;
    }
    return -1;
}

static int is_word_char(char c) { return c == '_' || isalnum((unsigned char)c); }
static int is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

/* trim ASCII whitespace: adjust the (b, len) view in place. */
static void trim(const char **b, size_t *len) {
    const char *p = *b; size_t n = *len;
    while (n && is_ws(*p)) { p++; n--; }
    while (n && is_ws(p[n - 1])) n--;
    *b = p; *len = n;
}

static char *dup_range(const char *b, size_t n) {
    char *r = (char *)malloc(n + 1);
    memcpy(r, b, n); r[n] = '\0';
    return r;
}
static char *dup_upper(const char *b, size_t n) {
    char *r = (char *)malloc(n + 1);
    for (size_t i = 0; i < n; i++) r[i] = (char)toupper((unsigned char)b[i]);
    r[n] = '\0';
    return r;
}

static const char *type_name(int code) {
    static const char *names[] = {"int", "str", "date"};
    if (code < 0 || code > 2) return "str";
    return names[code];
}

/* case-insensitive substring find of ASCII needle in [b, b+len); -1 if absent. */
static long ci_find(const char *b, size_t len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || nl > len) return -1;
    for (size_t i = 0; i + nl <= len; i++) {
        size_t j = 0;
        for (; j < nl; j++)
            if (toupper((unsigned char)b[i + j]) != toupper((unsigned char)needle[j])) break;
        if (j == nl) return (long)i;
    }
    return -1;
}

/* first occurrence of `needle` in [b,b+len) OUTSIDE single/double quotes; -1. */
static long find_outside_quotes(const char *b, size_t len, const char *needle) {
    size_t nl = strlen(needle);
    char q = 0;
    for (size_t i = 0; i + nl <= len; i++) {
        char c = b[i];
        if (q) { if (c == q) q = 0; continue; }
        if (c == '\'' || c == '"') { q = c; continue; }
        if (memcmp(b + i, needle, nl) == 0) return (long)i;
    }
    return -1;
}

/* -------------------------------------------------------------------------- */
/* schema helpers */

static int reldir_index_by_sid(const cparse_ctx_t *h, int32_t rel_sid) {
    if (rel_sid < 0) return -1;
    for (uint64_t i = 0; i < h->reldir_count; i++)
        if (h->reldir[i].rel_sid == rel_sid) return (int)i;
    return -1;
}

/* column type for (reldir index, col_sid); -1 if column not in that relation. */
static int col_type_by_sid(const cparse_ctx_t *h, int rdi, int32_t col_sid) {
    if (rdi < 0 || col_sid < 0) return -1;
    const reldir_t *rd = &h->reldir[rdi];
    for (int32_t k = 0; k < rd->n_cols; k++) {
        const relcol_t *rc = &h->relcol[rd->col_off + k];
        if (rc->col_sid == col_sid) return rc->type_code;
    }
    return -1;
}

/* find fkdir entry for a relation sid; NULL if the relation has no FK items. */
static const fkdir_t *find_fkdir(const cparse_ctx_t *h, int32_t rel_sid) {
    if (rel_sid < 0) return NULL;
    for (uint64_t i = 0; i < h->fkdir_count; i++)
        if (h->fkdir[i].rel_sid == rel_sid) return &h->fkdir[i];
    return NULL;
}

/* -------------------------------------------------------------------------- */
/* load / free */

void *cparse_load(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t len = (size_t)st.st_size;
    void *map = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NULL;

    const uint64_t *H = (const uint64_t *)map;
    if (H[H_MAGIC] != MAGIC || H[H_VERSION] < 2ull) { munmap(map, len); return NULL; }

    cparse_ctx_t *h = (cparse_ctx_t *)calloc(1, sizeof(cparse_ctx_t));
    if (!h) { munmap(map, len); return NULL; }
    h->map = map; h->map_len = len;
    const uint8_t *b = (const uint8_t *)map;

    h->str_count = H[H_STRPOOL_COUNT];
    const uint32_t *str_offs = (const uint32_t *)(b + H[H_STRPOOL_OFF]);
    const char *str_chars = (const char *)(b + H[H_STRPOOL_OFF] + (h->str_count + 1) * 4);
    h->strv = (char **)malloc(h->str_count * sizeof(char *));
    h->strlen_ = (uint32_t *)malloc(h->str_count * sizeof(uint32_t));
    for (uint64_t i = 0; i < h->str_count; i++) {
        uint32_t o0 = str_offs[i], o1 = str_offs[i + 1], l = o1 - o0;
        char *s = (char *)malloc(l + 1);
        memcpy(s, str_chars + o0, l); s[l] = '\0';
        h->strv[i] = s; h->strlen_[i] = l;
    }

    h->reldir = (const reldir_t *)(b + H[H_RELDIR_OFF]); h->reldir_count = H[H_RELDIR_COUNT];
    h->relcol = (const relcol_t *)(b + H[H_RELCOL_OFF]); h->relcol_count = H[H_RELCOL_COUNT];
    h->fkdir  = (const fkdir_t  *)(b + H[H_FKDIR_OFF]);  h->fkdir_count  = H[H_FKDIR_COUNT];
    h->fkitem = (const fkitem_t *)(b + H[H_FKITEM_OFF]); h->fkitem_count = H[H_FKITEM_COUNT];
    h->errbuf[0] = '\0';
    return h;
}

void cparse_free(void *hh) {
    cparse_ctx_t *h = (cparse_ctx_t *)hh;
    if (!h) return;
    if (h->strv) { for (uint64_t i = 0; i < h->str_count; i++) free(h->strv[i]); free(h->strv); }
    free(h->strlen_);
    free(h->parse_cache);
    if (h->map) munmap(h->map, h->map_len);
    free(h);
}

const char *cparse_error(void *hh) {
    cparse_ctx_t *h = (cparse_ctx_t *)hh;
    return h ? h->errbuf : "";
}

/* -------------------------------------------------------------------------- */
/* parse-building helpers */

static int find_vertex(parse_t *ps, const char *alias) {
    for (int i = 0; i < ps->n_vert; i++)
        if (strcmp(ps->verts[i].alias, alias) == 0) return i;
    return -1;
}

/* add join col (uppercase) to vertex if absent; return stored pointer. */
static char *vertex_add_join_col(vertex_t *v, const char *col) {
    for (int i = 0; i < v->n_jc; i++)
        if (strcmp(v->join_cols[i], col) == 0) return v->join_cols[i];
    if (v->n_jc >= MAX_JC) return NULL;
    char *c = dup_range(col, strlen(col));
    v->join_cols[v->n_jc++] = c;
    return c;
}

/* union-find over interned (vidx, col) nodes */
static int node_intern(parse_t *ps, int vidx, char *col) {
    for (int i = 0; i < ps->n_nodes; i++)
        if (ps->nodes[i].vidx == vidx && strcmp(ps->nodes[i].col, col) == 0) return i;
    if (ps->n_nodes >= MAX_NODES) return -1;
    int id = ps->n_nodes++;
    ps->nodes[id].vidx = vidx; ps->nodes[id].col = col;
    ps->parent[id] = id;
    return id;
}
static int uf_find(parse_t *ps, int x) {
    while (ps->parent[x] != x) { ps->parent[x] = ps->parent[ps->parent[x]]; x = ps->parent[x]; }
    return x;
}
static void uf_union(parse_t *ps, int a, int b) {
    int ra = uf_find(ps, a), rb = uf_find(ps, b);
    if (ra != rb) ps->parent[rb] = ra;   /* grouping only; numbering assigned later */
}

/* Python int(str): optional sign + ASCII digits, consuming the WHOLE trimmed
 * string. Returns 1 (out=value) on success, 0 on failure (caller keeps string). */
static int py_int(const char *s, long *out) {
    const char *p = s; size_t n = strlen(s);
    trim(&p, &n);
    if (n == 0) return 0;
    char buf[64];
    if (n >= sizeof(buf)) return 0;
    memcpy(buf, p, n); buf[n] = '\0';
    errno = 0;
    char *end = NULL;
    long v = strtol(buf, &end, 10);
    if (errno != 0 || end == buf || *end != '\0') return 0;
    *out = v;
    return 1;
}

/* strip a single matching pair of surrounding quotes (mirrors build_predicate). */
static void strip_quotes(const char **b, size_t *len) {
    const char *p = *b; size_t n = *len;
    if (n >= 1 && ((p[0] == '\'' && p[n - 1] == '\'') || (p[0] == '"' && p[n - 1] == '"'))) {
        *b = p + 1; *len = n - 1 >= 1 ? n - 2 : 0;
    }
}

/* Coerce a raw RHS literal to a typed value (mirrors build_predicate). */
typedef struct { int kind; long ival; double dval; char *sval; } tval_t;

static tval_t coerce_value(int type_code, const char *raw, size_t rlen) {
    tval_t t; t.kind = VK_STR; t.ival = 0; t.dval = 0.0; t.sval = NULL;
    const char *p = raw; size_t n = rlen;
    trim(&p, &n);
    strip_quotes(&p, &n);
    /* p/n is the stripped value string */
    if (type_code == TYPE_INT) {
        char *s = dup_range(p, n);
        long v;
        if (py_int(s, &v)) { t.kind = VK_INT; t.ival = v; free(s); }
        else { t.kind = VK_STR; t.sval = s; }     /* int() failed -> keep string */
        return t;
    }
    if (type_code == TYPE_DATE) {
        /* CorrBound port: the Python parser stores
         *   datetime.strptime(v, "%Y-%m-%d %H:%M:%S").timestamp()   (LOCAL epoch)
         * and DuckDB compares the histogram TIMESTAMP bounds against
         *   to_timestamp(epoch)::TIMESTAMP                          (LOCAL wall clock)
         * i.e. effectively against the literal's wall-clock time. We therefore encode
         * the literal as its wall-clock seconds interpreted as UTC (timegm), which is
         * exactly how export_blob.py encodes the TIMESTAMP bounds (DuckDB epoch()).
         * This is time-zone independent; it differs from the Python path only for
         * literals that fall into a DST gap of the session time zone. */
        char *s = dup_range(p, n);
        struct tm tmv; memset(&tmv, 0, sizeof(tmv));
        double epoch = 0.0;
        if (strptime(s, "%Y-%m-%d %H:%M:%S", &tmv) != NULL) {
            epoch = (double)timegm(&tmv);
        }
        free(s);
        t.kind = VK_FLOAT; t.dval = epoch;
        return t;
    }
    /* TYPE_STR (or anything else): keep the quote-stripped string */
    t.kind = VK_STR; t.sval = dup_range(p, n);
    return t;
}

/* compare two typed values of the SAME kind: <0,0,>0 (str = Python str order). */
static int tval_cmp(int kind, long ai, double ad, const char *as,
                    long bi, double bd, const char *bs) {
    if (kind == VK_INT) return ai < bi ? -1 : (ai > bi ? 1 : 0);
    if (kind == VK_FLOAT) return ad < bd ? -1 : (ad > bd ? 1 : 0);
    return str_cmp(as, strlen(as), bs, strlen(bs));
}

static void set_err(cparse_ctx_t *ctx, const char *msg) {
    snprintf(ctx->errbuf, sizeof(ctx->errbuf), "%s", msg);
}

/* -------------------------------------------------------------------------- */
/* Add a local predicate to a vertex (equality or MERGED inequality). */
static int add_local_predicate(parse_t *ps, int vidx, const char *col_up,
                               int type_code, const char *op,
                               const char *raw, size_t rlen) {
    vertex_t *v = &ps->verts[vidx];
    tval_t tv = coerce_value(type_code, raw, rlen);

    if (strcmp(op, "=") == 0) {
        if (v->n_eq >= MAX_EQ) { set_err(ps->ctx, "too many equalities"); return -1; }
        eq_t *e = &v->eqs[v->n_eq++];
        e->col = dup_range(col_up, strlen(col_up));
        e->kind = tv.kind; e->ival = tv.ival; e->dval = tv.dval; e->sval = tv.sval;
        e->type_code = type_code;
        return 0;
    }

    /* inequality: build the new bound */
    int new_has_left = 0, new_has_right = 0, new_left_incl = 1, new_right_incl = 1;
    if      (strcmp(op, ">")  == 0) { new_has_left = 1;  new_left_incl = 0; }
    else if (strcmp(op, ">=") == 0) { new_has_left = 1;  new_left_incl = 1; }
    else if (strcmp(op, "<")  == 0) { new_has_right = 1; new_right_incl = 0; }
    else if (strcmp(op, "<=") == 0) { new_has_right = 1; new_right_incl = 1; }
    else { set_err(ps->ctx, "unsupported operator"); if (tv.sval) free(tv.sval); return -1; }

    /* find existing inequality on the same column -> merge (mirror _merge_inequality) */
    ineq_t *base = NULL;
    for (int i = 0; i < v->n_ineq; i++)
        if (strcmp(v->ineqs[i].col, col_up) == 0) { base = &v->ineqs[i]; break; }

    if (base == NULL) {
        if (v->n_ineq >= MAX_INEQ) { set_err(ps->ctx, "too many inequalities"); if (tv.sval) free(tv.sval); return -1; }
        base = &v->ineqs[v->n_ineq++];
        memset(base, 0, sizeof(*base));
        base->col = dup_range(col_up, strlen(col_up));
        base->kind = tv.kind; base->type_code = type_code;
        base->left_incl = 1; base->right_incl = 1;
        if (new_has_left)  { base->has_left = 1;  base->left_ival = tv.ival;  base->left_dval = tv.dval;  base->left_sval = tv.sval;  base->left_incl = new_left_incl; }
        if (new_has_right) { base->has_right = 1; base->right_ival = tv.ival; base->right_dval = tv.dval; base->right_sval = tv.sval; base->right_incl = new_right_incl; }
        return 0;
    }

    /* merge into existing base (same col). newp has exactly one side. */
    int k = base->kind;
    if (new_has_left) {
        if (!base->has_left) {
            base->has_left = 1; base->left_ival = tv.ival; base->left_dval = tv.dval;
            base->left_sval = tv.sval; base->left_incl = new_left_incl;
        } else {
            int c = tval_cmp(k, tv.ival, tv.dval, tv.sval,
                             base->left_ival, base->left_dval, base->left_sval);
            if (c > 0) {                    /* new left larger -> adopt */
                if (base->left_sval) free(base->left_sval);
                base->left_ival = tv.ival; base->left_dval = tv.dval;
                base->left_sval = tv.sval; base->left_incl = new_left_incl;
            } else if (c == 0) {            /* same boundary -> tighten inclusivity */
                base->left_incl = base->left_incl && new_left_incl;
                if (tv.sval) free(tv.sval);
            } else {
                if (tv.sval) free(tv.sval);
            }
        }
    } else if (new_has_right) {
        if (!base->has_right) {
            base->has_right = 1; base->right_ival = tv.ival; base->right_dval = tv.dval;
            base->right_sval = tv.sval; base->right_incl = new_right_incl;
        } else {
            int c = tval_cmp(k, tv.ival, tv.dval, tv.sval,
                             base->right_ival, base->right_dval, base->right_sval);
            if (c < 0) {                    /* new right smaller -> adopt */
                if (base->right_sval) free(base->right_sval);
                base->right_ival = tv.ival; base->right_dval = tv.dval;
                base->right_sval = tv.sval; base->right_incl = new_right_incl;
            } else if (c == 0) {
                base->right_incl = base->right_incl && new_right_incl;
                if (tv.sval) free(tv.sval);
            } else {
                if (tv.sval) free(tv.sval);
            }
        }
    } else {
        if (tv.sval) free(tv.sval);
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* FROM item: "table [AS] alias" -> create/dedup a vertex. Returns 0 or -1. */
static int parse_from_item(parse_t *ps, const char *b, size_t len) {
    trim(&b, &len);
    if (len == 0) return 0;                 /* skip empty (trailing comma) */
    /* split on whitespace runs into up to 4 tokens */
    const char *tk[4]; size_t tl[4]; int nt = 0;
    size_t i = 0;
    while (i < len && nt < 4) {
        while (i < len && is_ws(b[i])) i++;
        if (i >= len) break;
        size_t start = i;
        while (i < len && !is_ws(b[i])) i++;
        tk[nt] = b + start; tl[nt] = i - start; nt++;
    }
    /* any leftover tokens -> too many (error, mirror the else branch) */
    while (i < len && is_ws(b[i])) i++;
    if (i < len) { set_err(ps->ctx, "cannot parse FROM item"); return -1; }

    const char *tbl; size_t tblen; const char *als; size_t alen;
    if (nt == 3 && tl[1] == 2 &&
        toupper((unsigned char)tk[1][0]) == 'A' && toupper((unsigned char)tk[1][1]) == 'S') {
        tbl = tk[0]; tblen = tl[0]; als = tk[2]; alen = tl[2];
    } else if (nt == 2) {
        tbl = tk[0]; tblen = tl[0]; als = tk[1]; alen = tl[1];
    } else if (nt == 1) {
        tbl = tk[0]; tblen = tl[0]; als = tk[0]; alen = tl[0];
    } else {
        set_err(ps->ctx, "cannot parse FROM item");
        return -1;
    }

    char *als_up = dup_upper(als, alen);
    char *tbl_up = dup_upper(tbl, tblen);
    int32_t rel_sid = str2sid(ps->ctx, tbl_up, strlen(tbl_up));
    int rdi = reldir_index_by_sid(ps->ctx, rel_sid);
    if (rdi < 0) { set_err(ps->ctx, "table not found in schema"); free(als_up); free(tbl_up); return -1; }

    int vi = find_vertex(ps, als_up);
    if (vi >= 0) {                          /* dict overwrite: update relation only */
        free(ps->verts[vi].relation);
        ps->verts[vi].relation = tbl_up;
        ps->verts[vi].relation_id = rdi;
        ps->verts[vi].rel_sid = rel_sid;
        free(als_up);
        return 0;
    }
    if (ps->n_vert >= MAX_VERT) { set_err(ps->ctx, "too many tables"); free(als_up); free(tbl_up); return -1; }
    vertex_t *v = &ps->verts[ps->n_vert++];
    memset(v, 0, sizeof(*v));
    v->alias = als_up; v->relation = tbl_up; v->relation_id = rdi; v->rel_sid = rel_sid;
    return 0;
}

/* one WHERE comparison. Returns 0 or -1. */
static int parse_comparison(parse_t *ps, const char *b, size_t len) {
    trim(&b, &len);
    if (len == 0) return 0;

    static const char *OPS[] = {"<=", ">=", "=", "<", ">"};
    long pos = -1; const char *op = NULL;
    for (int k = 0; k < 5; k++) {
        pos = find_outside_quotes(b, len, OPS[k]);
        if (pos >= 0) { op = OPS[k]; break; }
    }
    if (op == NULL) { set_err(ps->ctx, "no operator in condition"); return -1; }
    size_t oplen = strlen(op);

    const char *lhs = b; size_t llen = (size_t)pos;
    const char *rhs = b + pos + oplen; size_t rlen = len - pos - oplen;
    trim(&lhs, &llen);
    trim(&rhs, &rlen);

    /* LHS must be alias.col */
    const char *dot = memchr(lhs, '.', llen);
    if (dot == NULL) { set_err(ps->ctx, "unsupported left expression"); return -1; }
    size_t al = (size_t)(dot - lhs);
    char *la = dup_upper(lhs, al);
    char *lc = dup_upper(dot + 1, llen - al - 1);

    /* Is RHS a join? quote-aware: a quoted literal is NEVER a join. Else it is a
     * join iff it contains '.' and (dots removed) is not all-digits. */
    int is_join = 0;
    if (rlen >= 1 && (rhs[0] == '\'' || rhs[0] == '"')) {
        is_join = 0;
    } else {
        const char *rdot = memchr(rhs, '.', rlen);
        if (rdot != NULL) {
            int all_digits = 1, ndig = 0;
            for (size_t i = 0; i < rlen; i++) {
                if (rhs[i] == '.') continue;
                if (!isdigit((unsigned char)rhs[i])) { all_digits = 0; break; }
                ndig++;
            }
            is_join = !(all_digits && ndig > 0);
        }
    }

    if (is_join) {
        if (strcmp(op, "=") != 0) { set_err(ps->ctx, "only equality joins are supported"); free(la); free(lc); return -1; }
        const char *rdot = memchr(rhs, '.', rlen);
        size_t ral = (size_t)(rdot - rhs);
        char *ra = dup_upper(rhs, ral);
        char *rc = dup_upper(rdot + 1, rlen - ral - 1);

        int lv = find_vertex(ps, la);
        int rv = find_vertex(ps, ra);
        if (lv < 0 || rv < 0) { set_err(ps->ctx, "join references undeclared alias"); free(la); free(lc); free(ra); free(rc); return -1; }

        char *lcol = vertex_add_join_col(&ps->verts[lv], lc);
        char *rcol = vertex_add_join_col(&ps->verts[rv], rc);
        int ln = node_intern(ps, lv, lcol);
        int rn = node_intern(ps, rv, rcol);
        if (ln < 0 || rn < 0) { set_err(ps->ctx, "too many join nodes"); free(la); free(lc); free(ra); free(rc); return -1; }
        uf_union(ps, ln, rn);
        free(la); free(lc); free(ra); free(rc);
        return 0;
    }

    /* local predicate */
    int vi = find_vertex(ps, la);
    if (vi < 0) { set_err(ps->ctx, "predicate references undeclared alias"); free(la); free(lc); return -1; }
    int32_t col_sid = str2sid(ps->ctx, lc, strlen(lc));
    int type_code = col_type_by_sid(ps->ctx, ps->verts[vi].relation_id, col_sid);
    if (type_code < 0) { set_err(ps->ctx, "column not found in table"); free(la); free(lc); return -1; }
    int rc = add_local_predicate(ps, vi, lc, type_code, op, rhs, rlen);
    free(la); free(lc);
    return rc;
}

/* -------------------------------------------------------------------------- */
/* Build join_pool_map in the Python parser's order (vertices in FROM order, sorted cols). */
static void build_pools(parse_t *ps) {
    int pool_of_root[MAX_NODES];
    for (int i = 0; i < ps->n_nodes; i++) pool_of_root[i] = 0;
    int next_pool = 1;

    for (int vi = 0; vi < ps->n_vert; vi++) {
        vertex_t *v = &ps->verts[vi];
        /* sorted(join_columns): index order by str_cmp */
        int order[MAX_JC];
        for (int i = 0; i < v->n_jc; i++) order[i] = i;
        for (int a = 0; a < v->n_jc; a++)
            for (int c = a + 1; c < v->n_jc; c++) {
                const char *ca = v->join_cols[order[a]], *cc = v->join_cols[order[c]];
                if (str_cmp(ca, strlen(ca), cc, strlen(cc)) > 0) { int t = order[a]; order[a] = order[c]; order[c] = t; }
            }
        for (int oi = 0; oi < v->n_jc; oi++) {
            char *col = v->join_cols[order[oi]];
            int node = node_intern(ps, vi, col);      /* already interned */
            int root = uf_find(ps, node);
            if (pool_of_root[root] == 0) pool_of_root[root] = next_pool++;
            if (ps->n_pool < MAX_POOL) {
                pool_ent_t *pe = &ps->pool[ps->n_pool++];
                pe->alias = v->alias; pe->col = col; pe->vidx = vi;
                pe->rel_sid = v->rel_sid;
                pe->col_sid = str2sid(ps->ctx, col, strlen(col));
                pe->pool_id = pool_of_root[root];
            }
        }
    }
}

/* pk-fk annotation over the closed (complete-per-pool) edge set. */
static void annotate_pkfk(parse_t *ps) {
    cparse_ctx_t *h = ps->ctx;
    for (int i = 0; i < ps->n_pool; i++) {
        for (int j = i + 1; j < ps->n_pool; j++) {
            if (ps->pool[i].pool_id != ps->pool[j].pool_id) continue;
            pool_ent_t *m1 = &ps->pool[i], *m2 = &ps->pool[j];
            /* m1 as FK of m2 */
            const fkdir_t *d1 = find_fkdir(h, m1->rel_sid);
            if (d1) {
                for (int32_t k = 0; k < d1->n_items; k++) {
                    const fkitem_t *it = &h->fkitem[d1->item_off + k];
                    if (it->pk_rel_sid == m2->rel_sid && it->fk_sid == m1->col_sid && it->pk_sid == m2->col_sid) {
                        vertex_t *v = &ps->verts[m1->vidx];
                        if (v->n_pkfk < MAX_PKFK) {
                            v->pk_alias[v->n_pkfk] = dup_range(m2->alias, strlen(m2->alias));
                            v->pk_fk[v->n_pkfk] = dup_range(h->strv[it->fk_sid], strlen(h->strv[it->fk_sid]));
                            v->pk_pk[v->n_pkfk] = dup_range(h->strv[it->pk_sid], strlen(h->strv[it->pk_sid]));
                            v->n_pkfk++;
                        }
                    }
                }
            }
            /* m2 as FK of m1 */
            const fkdir_t *d2 = find_fkdir(h, m2->rel_sid);
            if (d2) {
                for (int32_t k = 0; k < d2->n_items; k++) {
                    const fkitem_t *it = &h->fkitem[d2->item_off + k];
                    if (it->pk_rel_sid == m1->rel_sid && it->fk_sid == m2->col_sid && it->pk_sid == m1->col_sid) {
                        vertex_t *v = &ps->verts[m2->vidx];
                        if (v->n_pkfk < MAX_PKFK) {
                            v->pk_alias[v->n_pkfk] = dup_range(m1->alias, strlen(m1->alias));
                            v->pk_fk[v->n_pkfk] = dup_range(h->strv[it->fk_sid], strlen(h->strv[it->fk_sid]));
                            v->pk_pk[v->n_pkfk] = dup_range(h->strv[it->pk_sid], strlen(h->strv[it->pk_sid]));
                            v->n_pkfk++;
                        }
                    }
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
void *cparse_parse(void *cc, const char *sql) {
    cparse_ctx_t *ctx = (cparse_ctx_t *)cc;
    if (!ctx) return NULL;
    ctx->errbuf[0] = '\0';

    /* s = sql.strip().rstrip(";").strip() */
    const char *s = sql; size_t slen = strlen(sql);
    trim(&s, &slen);
    while (slen && s[slen - 1] == ';') slen--;
    trim(&s, &slen);

    long i_from = ci_find(s, slen, "FROM");
    if (i_from < 0) { set_err(ctx, "No FROM clause found in the query."); return NULL; }
    long i_where = ci_find(s, slen, "WHERE");

    const char *from_b = s + i_from + 4;
    size_t from_len = (i_where >= 0 ? (size_t)(i_where - (i_from + 4)) : slen - (i_from + 4));
    trim(&from_b, &from_len);

    const char *where_b = NULL; size_t where_len = 0;
    if (i_where >= 0) { where_b = s + i_where + 5; where_len = slen - (i_where + 5); trim(&where_b, &where_len); }

    parse_t *ps;
    if (!ctx->parse_cache_busy) {
        if (!ctx->parse_cache) ctx->parse_cache = calloc(1, sizeof(parse_t));
        ps = (parse_t *)ctx->parse_cache;
        if (ps) { ps->n_vert = ps->n_nodes = ps->n_pool = 0; ctx->parse_cache_busy = 1; }
    } else {
        ps = (parse_t *)calloc(1, sizeof(parse_t));
    }
    if (!ps) { set_err(ctx, "out of memory"); return NULL; }
    ps->ctx = ctx;

    /* ---- FROM: split on ',' outside quotes ---- */
    {
        char q = 0; size_t seg = 0;
        for (size_t i = 0; i <= from_len; i++) {
            if (i < from_len) {
                char c = from_b[i];
                if (q) { if (c == q) q = 0; continue; }
                if (c == '\'' || c == '"') { q = c; continue; }
                if (c != ',') continue;
            }
            if (parse_from_item(ps, from_b + seg, i - seg) != 0) { cparse_free_parse(ps); return NULL; }
            seg = i + 1;
        }
    }
    if (ps->n_vert == 0) { set_err(ctx, "No valid table references found after FROM."); cparse_free_parse(ps); return NULL; }

    /* ---- WHERE: split on \bAND\b outside quotes ---- */
    if (where_len > 0) {
        char q = 0; size_t seg = 0; size_t i = 0;
        while (i < where_len) {
            char c = where_b[i];
            if (q) { if (c == q) q = 0; i++; continue; }
            if (c == '\'' || c == '"') { q = c; i++; continue; }
            if (i + 3 <= where_len &&
                (where_b[i] == 'A' || where_b[i] == 'a') &&
                (where_b[i + 1] == 'N' || where_b[i + 1] == 'n') &&
                (where_b[i + 2] == 'D' || where_b[i + 2] == 'd')) {
                int lb = (i == 0) || !is_word_char(where_b[i - 1]);
                int rb = (i + 3 >= where_len) || !is_word_char(where_b[i + 3]);
                if (lb && rb) {
                    if (parse_comparison(ps, where_b + seg, i - seg) != 0) { cparse_free_parse(ps); return NULL; }
                    seg = i + 3; i += 3; continue;
                }
            }
            i++;
        }
        if (parse_comparison(ps, where_b + seg, where_len - seg) != 0) { cparse_free_parse(ps); return NULL; }
    }

    build_pools(ps);
    annotate_pkfk(ps);
    return ps;
}

void cparse_free_parse(void *pp) {
    parse_t *ps = (parse_t *)pp;
    if (!ps) return;
    for (int i = 0; i < ps->n_vert; i++) {
        vertex_t *v = &ps->verts[i];
        free(v->alias); free(v->relation);
        for (int k = 0; k < v->n_eq; k++) { free(v->eqs[k].col); free(v->eqs[k].sval); }
        for (int k = 0; k < v->n_ineq; k++) { free(v->ineqs[k].col); free(v->ineqs[k].left_sval); free(v->ineqs[k].right_sval); }
        for (int k = 0; k < v->n_jc; k++) free(v->join_cols[k]);
        for (int k = 0; k < v->n_pkfk; k++) { free(v->pk_alias[k]); free(v->pk_fk[k]); free(v->pk_pk[k]); }
    }
    if (ps->ctx && (void *)ps == ps->ctx->parse_cache) { ps->ctx->parse_cache_busy = 0; return; }
    free(ps);
}

/* -------------------------------------------------------------------------- */
/* accessors */
#define PS ((parse_t *)p)
#define VOK(vi) ((vi) >= 0 && (vi) < PS->n_vert)

int cparse_num_vertices(void *p) { return PS->n_vert; }
const char *cparse_vertex_alias(void *p, int vi) { return VOK(vi) ? PS->verts[vi].alias : ""; }
const char *cparse_vertex_relation(void *p, int vi) { return VOK(vi) ? PS->verts[vi].relation : ""; }
int cparse_vertex_relation_id(void *p, int vi) { return VOK(vi) ? PS->verts[vi].relation_id : -1; }

int cparse_num_equalities(void *p, int vi) { return VOK(vi) ? PS->verts[vi].n_eq : 0; }
const char *cparse_eq_col(void *p, int vi, int ei) { return PS->verts[vi].eqs[ei].col; }
int cparse_eq_kind(void *p, int vi, int ei) { return PS->verts[vi].eqs[ei].kind; }
long cparse_eq_ival(void *p, int vi, int ei) { return PS->verts[vi].eqs[ei].ival; }
double cparse_eq_dval(void *p, int vi, int ei) { return PS->verts[vi].eqs[ei].dval; }
const char *cparse_eq_sval(void *p, int vi, int ei) { const char *s = PS->verts[vi].eqs[ei].sval; return s ? s : ""; }
const char *cparse_eq_type(void *p, int vi, int ei) { return type_name(PS->verts[vi].eqs[ei].type_code); }

int cparse_num_inequalities(void *p, int vi) { return VOK(vi) ? PS->verts[vi].n_ineq : 0; }
const char *cparse_ineq_col(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].col; }
int cparse_ineq_kind(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].kind; }
const char *cparse_ineq_type(void *p, int vi, int ii) { return type_name(PS->verts[vi].ineqs[ii].type_code); }
int cparse_ineq_has_left(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].has_left; }
long cparse_ineq_left_ival(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].left_ival; }
double cparse_ineq_left_dval(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].left_dval; }
const char *cparse_ineq_left_sval(void *p, int vi, int ii) { const char *s = PS->verts[vi].ineqs[ii].left_sval; return s ? s : ""; }
int cparse_ineq_left_incl(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].left_incl; }
int cparse_ineq_has_right(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].has_right; }
long cparse_ineq_right_ival(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].right_ival; }
double cparse_ineq_right_dval(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].right_dval; }
const char *cparse_ineq_right_sval(void *p, int vi, int ii) { const char *s = PS->verts[vi].ineqs[ii].right_sval; return s ? s : ""; }
int cparse_ineq_right_incl(void *p, int vi, int ii) { return PS->verts[vi].ineqs[ii].right_incl; }

int cparse_num_join_cols(void *p, int vi) { return VOK(vi) ? PS->verts[vi].n_jc : 0; }
const char *cparse_join_col(void *p, int vi, int ji) { return PS->verts[vi].join_cols[ji]; }

int cparse_num_pkfk(void *p, int vi) { return VOK(vi) ? PS->verts[vi].n_pkfk : 0; }
const char *cparse_pkfk_pkalias(void *p, int vi, int ki) { return PS->verts[vi].pk_alias[ki]; }
const char *cparse_pkfk_fk(void *p, int vi, int ki) { return PS->verts[vi].pk_fk[ki]; }
const char *cparse_pkfk_pk(void *p, int vi, int ki) { return PS->verts[vi].pk_pk[ki]; }

int cparse_num_pool_entries(void *p) { return PS->n_pool; }
const char *cparse_pool_alias(void *p, int i) { return PS->pool[i].alias; }
const char *cparse_pool_col(void *p, int i) { return PS->pool[i].col; }
int cparse_pool_id(void *p, int i) { return PS->pool[i].pool_id; }
