/* native_tensor.c -- ONE C call: parse + norms/idx fetch + tensor dot stats
 * (see native_tensor.h). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <strings.h>
#include <time.h>

#include "cparse.h"
#include "statidx.h"
#include "native.h"
#include "tensor_ip.h"
#include "native_tensor.h"

#define N_RAW    NF_N_RAW
#define MSP_CAP  4096
#define MAXMEM   1024
#define LOWBUF   (1 << 16)
#define OUT_CAP  16384
#define MAXCAND  16384   /* candidate rows over all members (variant "all") */

typedef struct {
    void *stat;          /* statidx handle */
    void *cp;            /* cparse ctx */
    void *tip;           /* tensor_ip handle or NULL */
    int   variant;       /* NT_VARIANT_ALL (default) or NT_VARIANT_MOST_SELECTIVE */
    long  counts[4];     /* last call: DotProdStats entries, 2-way dots, k>=3 IPs, candidates */
    char  errbuf[512];
} nt_t;

void *nt_load(const char *stat_blob, const char *tensor_blob)
{
    nt_t *h = (nt_t *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    h->stat = statidx_load(stat_blob);
    h->cp   = cparse_load(stat_blob);
    if (tensor_blob && tensor_blob[0]) h->tip = tensor_ip_load(tensor_blob);
    if (!h->stat || !h->cp || (tensor_blob && tensor_blob[0] && !h->tip)) {
        if (h->stat) statidx_free(h->stat);
        if (h->cp)   cparse_free(h->cp);
        if (h->tip)  tensor_ip_free(h->tip);
        free(h);
        return NULL;
    }
    return h;
}

void nt_free(void *hh)
{
    nt_t *h = (nt_t *)hh;
    if (!h) return;
    if (h->stat) statidx_free(h->stat);
    if (h->cp)   cparse_free(h->cp);
    if (h->tip)  tensor_ip_free(h->tip);
    free(h);
}

const char *nt_error(void *hh) { nt_t *h = (nt_t *)hh; return h ? h->errbuf : ""; }
int nt_set_threads(int n) { return tensor_ip_set_threads(n); }

int nt_set_variant(void *hh, int variant)
{
    nt_t *h = (nt_t *)hh;
    if (variant == NT_VARIANT_ALL || variant == NT_VARIANT_MOST_SELECTIVE) h->variant = variant;
    return h->variant;
}

void nt_last_counts(void *hh, long *out4)
{
    nt_t *h = (nt_t *)hh;
    for (int i = 0; i < 4; i++) out4[i] = h->counts[i];
}

static inline double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec * 1e-3;
}

/* lowercase-copy s into buf at *cur; return the copy (NUL-terminated) */
static const char *low(char *buf, int *cur, const char *s)
{
    if (*cur >= LOWBUF - 1) return "";        /* full: caller checks lcur afterwards */
    int off = *cur;
    const char *r = buf + off;
    while (*s && *cur < LOWBUF - 2) { buf[(*cur)++] = (char)tolower((unsigned char)*s); s++; }
    buf[(*cur)++] = '\0';
    return r;
}

static int intern(char *names, int cap, int *len, const char *s)
{
    int off = *len, sl = (int)strlen(s);
    if (off + sl + 1 > cap) return -1;
    memcpy(names + off, s, (size_t)sl);
    names[off + sl] = '\0';
    *len = off + sl + 1;
    return off;
}

int nt_fetch(void *hh, const char *sql, int p_max,
             int stat_cap, double *st_norm, int *st_alias_off, int *st_col_off, int *n_stat,
             int idx_cap, int *ix_kind, int *ix_alias_off, int *ix_col_off, long *ix_val, int *n_idx,
             int dot_cap, int *dot_pool, int *dot_k, int *dot_alias_off, int *dot_col_off,
             double *dot_est, int *n_dot,
             int names_cap, char *names, int *names_len,
             double *t_us)
{
    nt_t *h = (nt_t *)hh;
    h->errbuf[0] = '\0';
    *n_stat = *n_idx = *n_dot = 0;
    *names_len = 0;
    t_us[0] = t_us[1] = t_us[2] = 0.0;
    h->counts[0] = h->counts[1] = h->counts[2] = h->counts[3] = 0;
    int rc = 0;

    /* ---- 1. parse ---- */
    double t0 = now_us();
    void *p = cparse_parse(h->cp, sql);
    double t1 = now_us();
    t_us[0] = t1 - t0;
    if (!p) {
        snprintf(h->errbuf, sizeof(h->errbuf), "cparse_parse: %s", cparse_error(h->cp));
        return -1;
    }

    /* ---- 2. statistics + ids (+ most-selective predicates, variant most_selective) ---- */
    static int  ms_ao[MSP_CAP], ms_jo[MSP_CAP], ms_kind[MSP_CAP], ms_co[MSP_CAP];
    static long ms_val[MSP_CAP];
    nf_out_t o;
    memset(&o, 0, sizeof(o));
    o.stat_cap = stat_cap; o.idx_cap = idx_cap; o.names_cap = names_cap;
    /* the most selective predicates are only used by that tensor variant */
    o.msp_cap = (h->tip && h->variant == NT_VARIANT_MOST_SELECTIVE) ? MSP_CAP : 0;
    o.st_norm = st_norm; o.st_alias_off = st_alias_off; o.st_col_off = st_col_off;
    o.ix_kind = ix_kind; o.ix_alias_off = ix_alias_off; o.ix_col_off = ix_col_off; o.ix_val = ix_val;
    o.msp_alias_off = ms_ao; o.msp_jc_off = ms_jo; o.msp_kind = ms_kind;
    o.msp_col_off = ms_co; o.msp_val = ms_val;
    o.names = names;
    rc = native_fetch_parsed(h->stat, p, p_max, &o);
    double t2 = now_us();
    t_us[1] = t2 - t1;
    *n_stat = o.n_stat; *n_idx = o.n_idx; *names_len = o.names_len;
    if (rc != 0) {
        snprintf(h->errbuf, sizeof(h->errbuf), "fetch rc=%d: %s", rc, o.err);
        cparse_free_parse(p);
        return rc;
    }
    if (!h->tip) { cparse_free_parse(p); return 0; }

    /* ---- 3. tensor members (one per pool entry) and their candidate rows ----
     * most_selective: one candidate, the most selective predicate of (alias, join col) or none.
     * all           : one candidate per predicate of the alias (every equality -> its MCV row,
     *                 every merged range -> its bucket row; a predicate without an id -> the
     *                 unconstrained row) plus the unconstrained row (== CompressedTensor
     *                 _get_predicates_for_attribute / _extract_predicate_info, variant "all"). */
    static char lowbuf[LOWBUF]; int lcur = 0;
    static int mem_pool[MAXMEM], mem_ncand[MAXMEM];
    static const char *mem_rel[MAXMEM], *mem_jv[MAXMEM];
    static const char *mem_alias[MAXMEM], *mem_col[MAXMEM];
    static int cand_kind[MAXCAND];
    static const char *cand_dv[MAXCAND];
    static long cand_bucket[MAXCAND];
    int n_cand = 0;
    int nv = cparse_num_vertices(p);
    int npe = cparse_num_pool_entries(p);
    if (npe > MAXMEM) { snprintf(h->errbuf, sizeof(h->errbuf), "too many pool entries"); cparse_free_parse(p); return -3; }
    int n_members = 0;
    for (int i = 0; i < npe; i++) {
        const char *alias = cparse_pool_alias(p, i);
        const char *col   = cparse_pool_col(p, i);
        const char *rel = NULL;
        for (int vi = 0; vi < nv; vi++)
            if (strcmp(cparse_vertex_alias(p, vi), alias) == 0) { rel = cparse_vertex_relation(p, vi); break; }
        if (!rel) continue;
        int c_start = n_cand;
        if (h->variant == NT_VARIANT_MOST_SELECTIVE) {
            int kind = 0; const char *dv = ""; long bucket = -1;
            for (int m = 0; m < o.n_msp; m++) {
                if (strcmp(names + ms_ao[m], alias) == 0 && strcmp(names + ms_jo[m], col) == 0) {
                    if (ms_kind[m] == 1 || ms_kind[m] == 2) {
                        kind = ms_kind[m];
                        dv = (ms_co[m] >= 0) ? (names + ms_co[m]) : "";
                        bucket = ms_val[m];
                    }
                    break;
                }
            }
            if (n_cand >= MAXCAND) { snprintf(h->errbuf, sizeof(h->errbuf), "too many candidates"); cparse_free_parse(p); return -3; }
            cand_kind[n_cand] = kind;
            cand_dv[n_cand] = (kind == 0) ? "" : low(lowbuf, &lcur, dv);
            cand_bucket[n_cand] = bucket;
            n_cand++;
        } else {
            for (int m = 0; m <= o.n_idx; m++) {
                int kind = 0; const char *dv = ""; long bucket = -1;
                if (m < o.n_idx) {                           /* a predicate of this alias */
                    if (strcmp(names + ix_alias_off[m], alias) != 0) continue;
                    if (ix_val[m] >= 0) {
                        kind = (ix_kind[m] == 0) ? 1 : 2;    /* equality -> MCV, range -> RANGE */
                        dv = names + ix_col_off[m];
                        bucket = ix_val[m];
                    }
                }                                            /* m == n_idx: unconstrained */
                int dup = 0;
                for (int c = c_start; c < n_cand && !dup; c++)
                    dup = cand_kind[c] == kind && cand_bucket[c] == bucket
                          && (kind == 0 || strcasecmp(cand_dv[c], dv) == 0);
                if (dup) continue;
                if (n_cand >= MAXCAND) { snprintf(h->errbuf, sizeof(h->errbuf), "too many candidates"); cparse_free_parse(p); return -3; }
                cand_kind[n_cand] = kind;
                cand_dv[n_cand] = (kind == 0) ? "" : low(lowbuf, &lcur, dv);
                cand_bucket[n_cand] = bucket;
                n_cand++;
            }
        }
        int mi = n_members++;
        mem_pool[mi]   = cparse_pool_id(p, i);
        mem_rel[mi]    = low(lowbuf, &lcur, rel);
        mem_jv[mi]     = low(lowbuf, &lcur, col);
        mem_ncand[mi]  = n_cand - c_start;
        mem_alias[mi]  = alias;
        mem_col[mi]    = col;
    }
    if (lcur >= LOWBUF - 2) { snprintf(h->errbuf, sizeof(h->errbuf), "name buffer overflow"); cparse_free_parse(p); return -3; }

    /* ---- 4. DotProdStats ---- */
    static int  out_pool[OUT_CAP], out_k[OUT_CAP], out_mem[OUT_CAP * 5];
    static double out_est[OUT_CAP];
    int n_out = 0;
    int out_cap = dot_cap < OUT_CAP ? dot_cap : OUT_CAP;
    long n_ips[3] = {0, 0, 0};
    int trc = tensor_ip_full_cand(h->tip, n_members, mem_pool, mem_rel, mem_jv,
                                  mem_ncand, cand_kind, cand_dv, cand_bucket,
                                  out_cap, out_pool, out_k, out_mem, out_est, &n_out, n_ips);
    double t3 = now_us();
    t_us[2] = t3 - t2;
    if (trc != 0) {
        snprintf(h->errbuf, sizeof(h->errbuf), "tensor_ip_full_cand rc=%d: %s", trc, tensor_ip_error(h->tip));
        cparse_free_parse(p);
        return trc;
    }
    h->counts[0] = n_out; h->counts[1] = n_ips[0]; h->counts[2] = n_ips[1]; h->counts[3] = n_ips[2];

    /* ---- 5. emit ---- */
    for (int e = 0; e < n_out; e++) {
        dot_pool[e] = out_pool[e];
        dot_k[e]    = out_k[e];
        dot_est[e]  = out_est[e];
        for (int l = 0; l < 5; l++) { dot_alias_off[e * 5 + l] = -1; dot_col_off[e * 5 + l] = -1; }
        for (int l = 0; l < out_k[e]; l++) {
            int mi = out_mem[e * 5 + l];
            int ao = intern(names, names_cap, names_len, mem_alias[mi]);
            int co = intern(names, names_cap, names_len, mem_col[mi]);
            if (ao < 0 || co < 0) { snprintf(h->errbuf, sizeof(h->errbuf), "names overflow"); cparse_free_parse(p); return -5; }
            dot_alias_off[e * 5 + l] = ao;
            dot_col_off[e * 5 + l] = co;
        }
    }
    *n_dot = n_out;
    cparse_free_parse(p);
    return 0;
}
