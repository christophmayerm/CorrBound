/* statidx.c -- native (C) reader for stat_index.bin.
 *
 * Reproduces stat_index.py (the Python reference) bit-for-bit:
 *  - mmaps the blob, casts the 24 x u64 header, sets section pointers
 *  - string -> sid via binary search over the sorted utf-8 strpool
 *  - per-(rel,jv) norms-block gathering (own MCV/RANGE/NONMCV + pkfk MCV/RANGE)
 *  - most-selective (dedup rows, sort by (l1,row_idx)), predicate MIN-agg
 *    (nanmin over the dedup'd union then ^(1/i) transform), base full/safe.
 *
 * The bar is bit-identical float64: no rounding tricks; libm pow() matches
 * Python's float.__pow__ (both call the same libm), l1 is never NaN in the
 * catalog (verified) so the (l1,row_idx) sort is a total order.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "statidx.h"

#define I64_NULL  INT64_MIN
#define N_RAW     12

/* ---- on-disk packed record layouts (little-endian, must match blob_format) ---- */
typedef struct __attribute__((packed)) {
    int32_t  rel_sid, jv_sid;
    uint32_t row_start, row_count;
} blockdir_t;

typedef struct __attribute__((packed)) {
    int32_t rel_sid, col_sid, typ, offset, count;
} mcvdir_t;

typedef struct __attribute__((packed)) { int64_t value, mcv_id; } mcv_int_t;
typedef struct __attribute__((packed)) { uint32_t boff, blen; int64_t mcv_id; } mcv_str_t;
typedef struct __attribute__((packed)) { int32_t rel_sid, col_sid, offset, count; } histdir_t;
typedef struct __attribute__((packed)) { int32_t bucket, _p; int64_t lo, up; } hist_t;

typedef struct __attribute__((packed)) {
    uint8_t  agg;
    uint8_t  _p0[3];
    int32_t  pred_col_sid, pk_rel_sid, fk_sid, pk_sid;
    int64_t  pvid;
    double   raw[N_RAW];
} row_t;

/* MCV/RANGE index entry (agg in {1,2}), sorted by the 6-tuple then local.
 * A single key (pk_rel_sid,fk_sid,pk_sid,agg,pred_col_sid,pvid) may map to many
 * rows -- the reference's dict-list -- which a contiguous sorted run reproduces.
 * Own rows carry pk_rel_sid=fk_sid=pk_sid=-1 (verified), so own vs pkfk separate. */
typedef struct {
    int32_t pk_rel_sid, fk_sid, pk_sid, pred_col_sid;
    int64_t pvid;
    int32_t agg;
    int32_t local;
} kvent_t;

/* NONMCV index entry (agg==3, no pvid filter). Globally rare (<=4 rows). */
typedef struct {
    int32_t pk_rel_sid, fk_sid, pk_sid, pred_col_sid, local;
} nment_t;

/* Per-block indexes (mirror _Block): NOPRED sorted list + base_full_row,
 * plus the MCV/RANGE composite-key index and the NONMCV list. */
typedef struct {
    int      base_full_local;   /* -1 if no nopred rows (max pvid, tie max local) */
    int      nopred_n;
    int     *nopred_local;      /* sorted by (pvid, local) */
    int64_t *nopred_pvid;       /* parallel, ascending */
    kvent_t *kv; int kv_n;      /* agg in {1,2}, sorted by 6-tuple then local */
    nment_t *nm; int nm_n;      /* agg == 3 */
} blockidx_t;

/* ---- header field order (24 u64), identical to blob_format._HDR_FIELDS ---- */
enum {
    H_MAGIC=0, H_VERSION, H_PMAX, H_NRAW,
    H_STRPOOL_OFF, H_STRPOOL_COUNT,
    H_BLOCKDIR_OFF, H_BLOCKDIR_COUNT,
    H_ROWS_OFF, H_ROWS_COUNT, H_ROW_STRIDE,
    H_MCVDIR_OFF, H_MCVDIR_COUNT,
    H_MCV_INT_OFF, H_MCV_INT_COUNT,
    H_MCV_STR_OFF, H_MCV_STR_COUNT,
    H_MCV_STRPOOL_OFF, H_MCV_STRPOOL_BYTES,
    H_HISTDIR_OFF, H_HISTDIR_COUNT,
    H_HIST_OFF, H_HIST_COUNT,
    H_NFIELDS
};
#define MAGIC   0x53544158ull
#define VERSION 2ull   /* v2 appends a schema section (unused here) at header END */

typedef struct {
    void        *map;
    size_t       map_len;
    const uint8_t *base;

    /* strpool */
    const uint32_t *str_offs;   /* count+1 */
    const char     *str_chars;
    uint64_t        str_count;
    char          **strv;       /* null-terminated copies, for sid_str + bsearch */
    uint32_t       *strlen_;

    /* norm blocks */
    const blockdir_t *blockdir; uint64_t blockdir_count;
    blockidx_t       *blockidx;   /* parallel to blockdir: per-block NOPRED index */
    const uint8_t    *rows_base; uint64_t rows_count; uint64_t row_stride;

    /* mcv */
    const mcvdir_t  *mcvdir;  uint64_t mcvdir_count;
    const mcv_int_t *mcv_int; uint64_t mcv_int_count;
    const mcv_str_t *mcv_str; uint64_t mcv_str_count;
    const char      *mcv_strpool; uint64_t mcv_strpool_bytes;

    /* histograms */
    const histdir_t *histdir; uint64_t histdir_count;
    const hist_t    *hist;    uint64_t hist_count;

    /* per-call scratch (sized to the largest block) */
    int      *scr_idx;
    uint8_t  *scr_seen;
    uint64_t  max_block_rows;
} statidx_t;

#define ROW(H, gidx) ((const row_t*)((H)->rows_base + (size_t)(gidx) * (H)->row_stride))

/* -------------------------------------------------------------------------- */
/* lexicographic byte compare with shorter-is-less (== Python str/utf-8 sort). */
static int str_cmp(const char *a, size_t la, const char *b, size_t lb) {
    size_t n = la < lb ? la : lb;
    int c = memcmp(a, b, n);
    if (c) return c < 0 ? -1 : 1;
    if (la < lb) return -1;
    if (la > lb) return 1;
    return 0;
}

static int32_t str2sid(const statidx_t *h, const char *s, size_t len) {
    int64_t lo = 0, hi = (int64_t)h->str_count - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int c = str_cmp(s, len, h->strv[mid], h->strlen_[mid]);
        if (c == 0) return (int32_t)mid;
        if (c < 0) hi = mid - 1; else lo = mid + 1;
    }
    return -1;
}

/* Build "{REL}_{COL}" into buf (must be large enough); returns length. */
static size_t build_base(char *buf, const char *rel, const char *col) {
    size_t lr = strlen(rel), lc = strlen(col);
    memcpy(buf, rel, lr);
    buf[lr] = '_';
    memcpy(buf + lr + 1, col, lc);
    return lr + 1 + lc;
}

/* blockdir is sorted by (rel_sid, jv_sid) (verified) -> binary search.
 * Returns the block index (parallel to blockdir & blockidx) or -1. */
static int64_t find_block(const statidx_t *h, int32_t rs, int32_t js) {
    int64_t lo = 0, hi = (int64_t)h->blockdir_count - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        const blockdir_t *b = &h->blockdir[mid];
        if (b->rel_sid < rs || (b->rel_sid == rs && b->jv_sid < js)) lo = mid + 1;
        else if (b->rel_sid > rs || (b->rel_sid == rs && b->jv_sid > js)) hi = mid - 1;
        else return mid;
    }
    return -1;
}

static const mcvdir_t *find_mcvdir(const statidx_t *h, int32_t rel_sid) {
    for (uint64_t i = 0; i < h->mcvdir_count; i++)
        if (h->mcvdir[i].rel_sid == rel_sid) return &h->mcvdir[i];
    return NULL;
}
static const histdir_t *find_histdir(const statidx_t *h, int32_t rel_sid) {
    for (uint64_t i = 0; i < h->histdir_count; i++)
        if (h->histdir[i].rel_sid == rel_sid) return &h->histdir[i];
    return NULL;
}

/* pow-transform: raw column c -> [c<2||c>p_max ? v : v^(1/c)]; NaN stays NaN. */
static void pow_transform(const double *raw, int p_max, double *out) {
    for (int c = 0; c < N_RAW; c++) {
        double v = raw[c];
        if (isnan(v)) { out[c] = NAN; continue; }
        if (c >= 2 && c <= p_max) out[c] = pow(v, 1.0 / (double)c);
        else out[c] = v;
    }
}

/* ---- qsort comparators (single-threaded; file-static context) ---- */
static const statidx_t *g_h;
static uint32_t g_start;

static int cmp_l1(const void *pa, const void *pb) {
    int a = *(const int *)pa, b = *(const int *)pb;
    double la = ROW(g_h, g_start + a)->raw[1];
    double lb = ROW(g_h, g_start + b)->raw[1];
    if (la < lb) return -1;
    if (la > lb) return 1;
    return a < b ? -1 : (a > b ? 1 : 0);
}
typedef struct { int64_t pvid; int local; } nopred_pair_t;
static int cmp_nopred(const void *pa, const void *pb) {
    const nopred_pair_t *a = (const nopred_pair_t *)pa, *b = (const nopred_pair_t *)pb;
    if (a->pvid < b->pvid) return -1;
    if (a->pvid > b->pvid) return 1;
    return a->local < b->local ? -1 : (a->local > b->local ? 1 : 0);
}

/* 6-tuple compare of a kv entry against a target key (local ignored). */
static inline int cmp6(const kvent_t *e, int32_t prs, int32_t fks, int32_t pks,
                       int32_t agg, int32_t pcs, int64_t pv) {
    if (e->pk_rel_sid != prs) return e->pk_rel_sid < prs ? -1 : 1;
    if (e->fk_sid     != fks) return e->fk_sid     < fks ? -1 : 1;
    if (e->pk_sid     != pks) return e->pk_sid     < pks ? -1 : 1;
    if (e->agg        != agg) return e->agg        < agg ? -1 : 1;
    if (e->pred_col_sid != pcs) return e->pred_col_sid < pcs ? -1 : 1;
    if (e->pvid       != pv)  return e->pvid       < pv  ? -1 : 1;
    return 0;
}
static int cmp_kv(const void *pa, const void *pb) {
    const kvent_t *a = (const kvent_t *)pa, *b = (const kvent_t *)pb;
    int c = cmp6(a, b->pk_rel_sid, b->fk_sid, b->pk_sid, b->agg, b->pred_col_sid, b->pvid);
    if (c) return c;
    return a->local < b->local ? -1 : (a->local > b->local ? 1 : 0);
}

/* ---- indexed row gathering (dedup via scr_seen; appends into scr_idx) ---- */
static inline void add_local(statidx_t *h, int local, int *m) {
    if (!h->scr_seen[local]) { h->scr_seen[local] = 1; h->scr_idx[(*m)++] = local; }
}

/* MCV/RANGE (agg in {1,2}) exact-key range from the sorted composite index. */
static void gather_kv(statidx_t *h, const blockidx_t *bx, int32_t agg,
                      int32_t prs, int32_t fks, int32_t pks, int32_t pcs,
                      int64_t pv, int *m) {
    const kvent_t *kv = bx->kv;
    int n = bx->kv_n, lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cmp6(&kv[mid], prs, fks, pks, agg, pcs, pv) < 0) lo = mid + 1; else hi = mid;
    }
    for (int i = lo; i < n && cmp6(&kv[i], prs, fks, pks, agg, pcs, pv) == 0; i++)
        add_local(h, kv[i].local, m);
}

/* NONMCV (agg==3): tiny per-block list, matched without a pvid filter. */
static void gather_nm(statidx_t *h, const blockidx_t *bx,
                      int32_t prs, int32_t fks, int32_t pks, int32_t pcs, int *m) {
    for (int i = 0; i < bx->nm_n; i++) {
        const nment_t *e = &bx->nm[i];
        if (e->pk_rel_sid == prs && e->fk_sid == fks && e->pk_sid == pks &&
            e->pred_col_sid == pcs)
            add_local(h, e->local, m);
    }
}

/* -------------------------------------------------------------------------- */
void *statidx_load(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t len = (size_t)st.st_size;
    void *map = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NULL;

    const uint64_t *H = (const uint64_t *)map;
    if (H[H_MAGIC] != MAGIC || H[H_VERSION] < 1ull || H[H_VERSION] > VERSION ||
        H[H_NRAW] != N_RAW) {
        munmap(map, len);
        return NULL;
    }

    statidx_t *h = (statidx_t *)calloc(1, sizeof(statidx_t));
    if (!h) { munmap(map, len); return NULL; }
    h->map = map; h->map_len = len; h->base = (const uint8_t *)map;

    const uint8_t *b = h->base;
    h->str_count      = H[H_STRPOOL_COUNT];
    h->str_offs       = (const uint32_t *)(b + H[H_STRPOOL_OFF]);
    h->str_chars      = (const char *)(b + H[H_STRPOOL_OFF] + (h->str_count + 1) * 4);

    h->blockdir       = (const blockdir_t *)(b + H[H_BLOCKDIR_OFF]);
    h->blockdir_count = H[H_BLOCKDIR_COUNT];
    h->rows_base      = b + H[H_ROWS_OFF];
    h->rows_count     = H[H_ROWS_COUNT];
    h->row_stride     = H[H_ROW_STRIDE];

    h->mcvdir         = (const mcvdir_t *)(b + H[H_MCVDIR_OFF]);
    h->mcvdir_count   = H[H_MCVDIR_COUNT];
    h->mcv_int        = (const mcv_int_t *)(b + H[H_MCV_INT_OFF]);
    h->mcv_int_count  = H[H_MCV_INT_COUNT];
    h->mcv_str        = (const mcv_str_t *)(b + H[H_MCV_STR_OFF]);
    h->mcv_str_count  = H[H_MCV_STR_COUNT];
    h->mcv_strpool    = (const char *)(b + H[H_MCV_STRPOOL_OFF]);
    h->mcv_strpool_bytes = H[H_MCV_STRPOOL_BYTES];

    h->histdir        = (const histdir_t *)(b + H[H_HISTDIR_OFF]);
    h->histdir_count  = H[H_HISTDIR_COUNT];
    h->hist           = (const hist_t *)(b + H[H_HIST_OFF]);
    h->hist_count     = H[H_HIST_COUNT];

    /* materialize null-terminated string copies (for sid_str + bsearch) */
    h->strv    = (char **)malloc(h->str_count * sizeof(char *));
    h->strlen_ = (uint32_t *)malloc(h->str_count * sizeof(uint32_t));
    for (uint64_t i = 0; i < h->str_count; i++) {
        uint32_t o0 = h->str_offs[i], o1 = h->str_offs[i + 1];
        uint32_t l = o1 - o0;
        char *s = (char *)malloc(l + 1);
        memcpy(s, h->str_chars + o0, l);
        s[l] = '\0';
        h->strv[i] = s;
        h->strlen_[i] = l;
    }

    /* scratch sized to the largest block */
    uint64_t maxr = 1;
    for (uint64_t i = 0; i < h->blockdir_count; i++)
        if (h->blockdir[i].row_count > maxr) maxr = h->blockdir[i].row_count;
    h->max_block_rows = maxr;
    h->scr_idx  = (int *)malloc(maxr * sizeof(int));
    h->scr_seen = (uint8_t *)calloc(maxr, 1);

    /* per-block indexes: NOPRED (base_full O(1)/base_safe O(log)) + composite
     * MCV/RANGE key index + NONMCV list (gather O(log block + matches)). */
    h->blockidx = (blockidx_t *)calloc(h->blockdir_count, sizeof(blockidx_t));
    nopred_pair_t *tmp = (nopred_pair_t *)malloc(maxr * sizeof(nopred_pair_t));
    for (uint64_t bi = 0; bi < h->blockdir_count; bi++) {
        uint32_t start = h->blockdir[bi].row_start, count = h->blockdir[bi].row_count;
        blockidx_t *bx = &h->blockidx[bi];
        int m = 0, best = -1; int64_t best_pv = 0;
        int kvn = 0, nmn = 0;
        for (uint32_t local = 0; local < count; local++) {
            const row_t *r = ROW(h, start + local);
            uint8_t a = r->agg;
            if (a == 1 || a == 2) kvn++;
            else if (a == 3) nmn++;
            else if (a == 0 && r->pk_rel_sid == -1 && r->pvid != I64_NULL) {
                tmp[m].pvid = r->pvid; tmp[m].local = (int)local; m++;
                if (best < 0 || r->pvid > best_pv || (r->pvid == best_pv && (int)local > best)) {
                    best_pv = r->pvid; best = (int)local;
                }
            }
        }
        /* NOPRED */
        qsort(tmp, m, sizeof(nopred_pair_t), cmp_nopred);
        bx->base_full_local = best;
        bx->nopred_n = m;
        if (m) {
            bx->nopred_local = (int *)malloc(m * sizeof(int));
            bx->nopred_pvid  = (int64_t *)malloc(m * sizeof(int64_t));
            for (int k = 0; k < m; k++) { bx->nopred_local[k] = tmp[k].local; bx->nopred_pvid[k] = tmp[k].pvid; }
        }
        /* MCV/RANGE composite index + NONMCV list */
        bx->kv = kvn ? (kvent_t *)malloc(kvn * sizeof(kvent_t)) : NULL;
        bx->nm = nmn ? (nment_t *)malloc(nmn * sizeof(nment_t)) : NULL;
        bx->kv_n = kvn; bx->nm_n = nmn;
        int ki = 0, ni = 0;
        for (uint32_t local = 0; local < count; local++) {
            const row_t *r = ROW(h, start + local);
            uint8_t a = r->agg;
            if (a == 1 || a == 2) {
                kvent_t *e = &bx->kv[ki++];
                e->pk_rel_sid = r->pk_rel_sid; e->fk_sid = r->fk_sid; e->pk_sid = r->pk_sid;
                e->pred_col_sid = r->pred_col_sid; e->pvid = r->pvid; e->agg = a; e->local = (int)local;
            } else if (a == 3) {
                nment_t *e = &bx->nm[ni++];
                e->pk_rel_sid = r->pk_rel_sid; e->fk_sid = r->fk_sid; e->pk_sid = r->pk_sid;
                e->pred_col_sid = r->pred_col_sid; e->local = (int)local;
            }
        }
        qsort(bx->kv, kvn, sizeof(kvent_t), cmp_kv);
    }
    free(tmp);
    return h;
}

void statidx_free(void *hh) {
    statidx_t *h = (statidx_t *)hh;
    if (!h) return;
    if (h->strv) { for (uint64_t i = 0; i < h->str_count; i++) free(h->strv[i]); free(h->strv); }
    free(h->strlen_);
    free(h->scr_idx);
    free(h->scr_seen);
    if (h->blockidx) {
        for (uint64_t i = 0; i < h->blockdir_count; i++) {
            free(h->blockidx[i].nopred_local);
            free(h->blockidx[i].nopred_pvid);
            free(h->blockidx[i].kv);
            free(h->blockidx[i].nm);
        }
        free(h->blockidx);
    }
    if (h->map) munmap(h->map, h->map_len);
    free(h);
}

const char *statidx_sid_str(void *hh, int sid) {
    statidx_t *h = (statidx_t *)hh;
    if (sid < 0 || (uint64_t)sid >= h->str_count) return "";
    return h->strv[sid];
}

/* -------------------------------------------------------------------------- */
long statidx_mcv_id_int(void *hh, const char *rel, const char *col, long value) {
    statidx_t *h = (statidx_t *)hh;
    char buf[256];
    size_t n = build_base(buf, rel, col);
    int32_t sid = str2sid(h, buf, n);
    if (sid < 0) return -1;
    const mcvdir_t *d = find_mcvdir(h, sid);
    if (!d || d->typ != 0) return -1;
    int64_t lo = d->offset, hi = (int64_t)d->offset + d->count - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int64_t v = h->mcv_int[mid].value;
        if (v < value) lo = mid + 1;
        else if (v > value) hi = mid - 1;
        else return (long)h->mcv_int[mid].mcv_id;
    }
    return -1;
}

long statidx_mcv_id_str(void *hh, const char *rel, const char *col, const char *value) {
    statidx_t *h = (statidx_t *)hh;
    char buf[256];
    size_t n = build_base(buf, rel, col);
    int32_t sid = str2sid(h, buf, n);
    if (sid < 0) return -1;
    const mcvdir_t *d = find_mcvdir(h, sid);
    if (!d || d->typ != 1) return -1;
    size_t vlen = strlen(value);
    int64_t lo = d->offset, hi = (int64_t)d->offset + d->count - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        const mcv_str_t *e = &h->mcv_str[mid];
        int c = str_cmp(value, vlen, h->mcv_strpool + e->boff, e->blen);
        if (c < 0) hi = mid - 1;
        else if (c > 0) lo = mid + 1;
        else return (long)e->mcv_id;
    }
    return -1;
}

long statidx_range_id(void *hh, const char *rel, const char *col,
                      int has_left, long left, int has_right, long right) {
    statidx_t *h = (statidx_t *)hh;
    char buf[256];
    size_t n = build_base(buf, rel, col);
    int32_t sid = str2sid(h, buf, n);
    if (sid < 0) return -1;
    const histdir_t *d = find_histdir(h, sid);
    if (!d) return -1;
    long best = -1; int found = 0;
    for (int k = d->offset; k < d->offset + d->count; k++) {
        const hist_t *e = &h->hist[k];
        int left_ok, right_ok;
        if (has_left)  left_ok  = (e->lo == I64_NULL) || (e->lo <= left);
        else           left_ok  = (e->lo == I64_NULL);
        if (has_right) right_ok = (e->up == I64_NULL) || (e->up >= right);
        else           right_ok = (e->up == I64_NULL);
        if (left_ok && right_ok) {
            if (!found || e->bucket < best) { best = e->bucket; found = 1; }
        }
    }
    return found ? best : -1;
}

/* -------------------------------------------------------------------------- */
int statidx_most_selective(void *hh, const char *rel, const char *jv,
                           int n, const int *agg_code, const char **pred_col,
                           const long *pvid,
                           int cap, int *out_agg, int *out_pred_col_sid,
                           long *out_pvid) {
    statidx_t *h = (statidx_t *)hh;
    int32_t rs = str2sid(h, rel, strlen(rel));
    int32_t js = str2sid(h, jv, strlen(jv));
    if (rs < 0 || js < 0) return 0;
    int64_t bi = find_block(h, rs, js);
    if (bi < 0) return 0;
    uint32_t start = h->blockdir[bi].row_start;
    const blockidx_t *bx = &h->blockidx[bi];

    int m = 0;
    for (int j = 0; j < n; j++) {
        int32_t col_sid = str2sid(h, pred_col[j], strlen(pred_col[j]));
        int a = agg_code[j];
        if (a == 1 || a == 2) gather_kv(h, bx, a, -1, -1, -1, col_sid, (int64_t)pvid[j], &m);
        else if (a == 3)      gather_nm(h, bx, -1, -1, -1, col_sid, &m);
    }
    g_h = h; g_start = start;
    qsort(h->scr_idx, m, sizeof(int), cmp_l1);
    for (int k = 0; k < m; k++) h->scr_seen[h->scr_idx[k]] = 0;

    if (m > cap) return -1;
    for (int k = 0; k < m; k++) {
        const row_t *r = ROW(h, start + h->scr_idx[k]);
        out_agg[k]          = r->agg;
        out_pred_col_sid[k] = r->pred_col_sid;
        out_pvid[k]         = (r->pvid == I64_NULL) ? -1 : (long)r->pvid;
    }
    return m;
}

/* -------------------------------------------------------------------------- */
int statidx_predicate_norms(void *hh, const char *rel, const char *jv, int p_max,
                            int n_own, const int *own_agg, const char **own_col,
                            const long *own_pvid,
                            int n_pk, const char **pk_rel, const char **pk_fk,
                            const char **pk_pk, const int *pk_agg,
                            const char **pk_col, const long *pk_pvid,
                            double *out12) {
    statidx_t *h = (statidx_t *)hh;
    for (int c = 0; c < N_RAW; c++) out12[c] = NAN;
    if (n_own + n_pk == 0) return -1;

    int32_t rs = str2sid(h, rel, strlen(rel));
    int32_t js = str2sid(h, jv, strlen(jv));
    if (rs < 0 || js < 0) return 0;
    int64_t bi = find_block(h, rs, js);
    if (bi < 0) return 0;
    uint32_t start = h->blockdir[bi].row_start;
    const blockidx_t *bx = &h->blockidx[bi];

    int m = 0;
    /* own conditions (pk fields all -1) */
    for (int j = 0; j < n_own; j++) {
        int32_t col_sid = str2sid(h, own_col[j], strlen(own_col[j]));
        int a = own_agg[j];
        if (a == 1 || a == 2) gather_kv(h, bx, a, -1, -1, -1, col_sid, (int64_t)own_pvid[j], &m);
        else if (a == 3)      gather_nm(h, bx, -1, -1, -1, col_sid, &m);
    }
    /* pkfk conditions */
    for (int j = 0; j < n_pk; j++) {
        int32_t prs = str2sid(h, pk_rel[j], strlen(pk_rel[j]));
        if (prs < 0) continue;   /* no pkfk row can carry a pk_rel absent from the pool */
        int32_t fks = str2sid(h, pk_fk[j], strlen(pk_fk[j]));
        int32_t pks = str2sid(h, pk_pk[j], strlen(pk_pk[j]));
        int32_t col_sid = str2sid(h, pk_col[j], strlen(pk_col[j]));
        int a = pk_agg[j];
        if (a == 1 || a == 2) gather_kv(h, bx, a, prs, fks, pks, col_sid, (int64_t)pk_pvid[j], &m);
        else if (a == 3)      gather_nm(h, bx, prs, fks, pks, col_sid, &m);
    }

    if (m == 0) return 0;   /* SQL MIN over empty -> all NULL */

    double mn[N_RAW];
    for (int c = 0; c < N_RAW; c++) mn[c] = NAN;
    for (int k = 0; k < m; k++) {
        const row_t *r = ROW(h, start + h->scr_idx[k]);
        for (int c = 0; c < N_RAW; c++) {
            double v = r->raw[c];
            if (!isnan(v) && (isnan(mn[c]) || v < mn[c])) mn[c] = v;
        }
    }
    for (int k = 0; k < m; k++) h->scr_seen[h->scr_idx[k]] = 0;

    pow_transform(mn, p_max, out12);
    return 1;
}

/* -------------------------------------------------------------------------- */
int statidx_base_full(void *hh, const char *rel, const char *jv, int p_max, double *out12) {
    statidx_t *h = (statidx_t *)hh;
    for (int c = 0; c < N_RAW; c++) out12[c] = NAN;
    int32_t rs = str2sid(h, rel, strlen(rel));
    int32_t js = str2sid(h, jv, strlen(jv));
    if (rs < 0 || js < 0) return 0;
    int64_t bi = find_block(h, rs, js);
    if (bi < 0) return 0;
    uint32_t start = h->blockdir[bi].row_start;
    int best = h->blockidx[bi].base_full_local;   /* max (pvid, local); -1 if none */
    if (best < 0) return 0;
    double buf[N_RAW];
    const row_t *r = ROW(h, start + best);
    for (int c = 0; c < N_RAW; c++) buf[c] = r->raw[c];   /* packed -> aligned */
    pow_transform(buf, p_max, out12);
    return 1;
}

int statidx_base_safe(void *hh, const char *rel, const char *jv, long prefix,
                      int p_max, double *out12) {
    statidx_t *h = (statidx_t *)hh;
    for (int c = 0; c < N_RAW; c++) out12[c] = NAN;
    int32_t rs = str2sid(h, rel, strlen(rel));
    int32_t js = str2sid(h, jv, strlen(jv));
    if (rs < 0 || js < 0) return 0;
    int64_t bi = find_block(h, rs, js);
    if (bi < 0) return 0;
    uint32_t start = h->blockdir[bi].row_start;
    const blockidx_t *bx = &h->blockidx[bi];
    int m = bx->nopred_n;
    if (m == 0) return 0;

    int pos;
    if (prefix == -1) {
        pos = 0;                            /* min pvid */
    } else {
        /* bisect_left: first index with nopred_pvid >= prefix */
        int lo = 0, hi = m;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (bx->nopred_pvid[mid] < prefix) lo = mid + 1; else hi = mid;
        }
        pos = lo;
        if (pos >= m) return 0;
    }
    double buf[N_RAW];
    const row_t *r = ROW(h, start + bx->nopred_local[pos]);
    for (int c = 0; c < N_RAW; c++) buf[c] = r->raw[c];   /* packed -> aligned */
    pow_transform(buf, p_max, out12);
    return 1;
}

/* Pure-C micro-benchmark: run statidx_predicate_norms `iters` times with the
 * same args (no per-iter ctypes/Python marshalling). Returns wall nanoseconds. */
long statidx_bench_predicate_norms(void *hh, const char *rel, const char *jv, int p_max,
                                   int n_own, const int *own_agg, const char **own_col,
                                   const long *own_pvid,
                                   int n_pk, const char **pk_rel, const char **pk_fk,
                                   const char **pk_pk, const int *pk_agg,
                                   const char **pk_col, const long *pk_pvid, int iters) {
    double out12[N_RAW];
    volatile double sink = 0.0;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < iters; i++) {
        statidx_predicate_norms(hh, rel, jv, p_max, n_own, own_agg, own_col, own_pvid,
                                n_pk, pk_rel, pk_fk, pk_pk, pk_agg, pk_col, pk_pvid, out12);
        sink += out12[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    (void)sink;
    return (long)((b.tv_sec - a.tv_sec) * 1000000000L + (b.tv_nsec - a.tv_nsec));
}
