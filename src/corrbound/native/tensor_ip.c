/* tensor_ip.c -- ALL-C tensor inner-product path (see tensor_ip.h).
 * A map key may be missing from one pickle (checked at use), D = max matrix width.
 *
 * Loads the tensor.bin blob, resolves degree-vector rows (get_cached_index),
 * enumerates 2/3/4/5-relation subqueries, and computes the 2-way SVD dots and the
 * k>=3 IPs by REUSING the ckernel.c kernels (fused dense alpha + leader-probe
 * sparse), preserving their FE_UPWARD soundness. Compiled together with ckernel.c.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "tensor_ip.h"

#include <immintrin.h>

/* ---- ckernel.c kernels (reused; same translation-unit link) ---- */
extern void kway_alpha_fused_task(
    const uint32_t *sp_data, const uint32_t *sp_col, const int64_t *sp_indptr,
    const int64_t *row_ids, int32_t n_rows, int64_t D,
    const int32_t *trows, const int32_t *tk, int32_t n_tasks, int32_t kmax,
    const int32_t *ops, int32_t n_ops, const int32_t *task_slot, int32_t n_slots,
    int64_t chunk, double *out);
extern void kway_ip_batch_d32c32(
    const uint32_t *data, const uint32_t *col, const int64_t *row_ptr,
    const int32_t *task_k, const int32_t *task_rows, double *out, int64_t n_tasks);
extern int kway_set_threads(int n);

#define KMAX 5
#define T_SPARSE 2000        /* dense/sparse crossover */
#define BUCKET_BIAS 1
#ifndef SCRATCH_BUDGET
#define SCRATCH_BUDGET (48 * 1024)    /* bytes of f64 scratch per thread, dense kernel (best of 512/128/48 KiB here) */
#endif

/* header field indices (== tensor_blob._HDR_FIELDS order) */
enum {
    H_MAGIC, H_VERSION, H_D, H_NGID, H_NJVC2, H_NDV, H_TOTROWS, H_NNZ,
    H_STRPOOL_OFF, H_STRPOOL_CNT, H_GIDTAB_OFF, H_ROWBASE_OFF,
    H_CSR_DATA_OFF, H_CSR_COL_OFF, H_ROWPTR_OFF, H_SUPP_OFF, H_PRES_OFF,
    H_DVPOOL_OFF, H_KMAP_OFF, H_KMAP_N, H_TWOMAP_OFF, H_TWOMAP_N,
    H_TWOXDIR_OFF, H_TWOXPOOL_OFF, H_TWOXPOOL_FLOATS
};
#define MAGIC 0x54495042u
#define VERSION 1

typedef struct {
    void   *map; size_t map_size;
    int64_t D; int n_gid; int n_jvc2; int n_dv; int64_t total_rows; int64_t nnz;
    const uint32_t *str_off; const char *str_blob; int str_count;
    const int32_t  *gidtab;    /* n_gid*8 */
    const int64_t  *row_base;  /* n_gid+1 */
    const uint32_t *csr_data, *csr_col;
    const int64_t  *row_ptr;   /* total_rows+1 */
    const double   *supp;      /* 3*total_rows */
    const uint8_t  *pres;      /* 3*total_rows */
    const int32_t  *dvpool;    /* n_dv sids */
    const uint64_t *kmap_key; const int32_t *kmap_val; int64_t kmap_n;
    const uint64_t *twomap_key; const int32_t *twomap_val; int64_t twomap_n;
    const int32_t  *twox_dir;  /* n_jvc2*4: rank, n_rows, off, pad */
    const float    *twox_pool;
    char errbuf[512];
} tip_t;

/* -------------------------------------------------------------------------- */
static inline const char *P(void *base, uint64_t off) { return (const char *)base + off; }

void *tensor_ip_load(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;
    void *m = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return NULL;

    const uint64_t *H = (const uint64_t *)m;
    if (H[H_MAGIC] != MAGIC || H[H_VERSION] != VERSION) { munmap(m, sz); return NULL; }

    tip_t *h = (tip_t *)calloc(1, sizeof(*h));
    if (!h) { munmap(m, sz); return NULL; }
    h->map = m; h->map_size = sz;
    h->D = (int64_t)H[H_D]; h->n_gid = (int)H[H_NGID]; h->n_jvc2 = (int)H[H_NJVC2];
    h->n_dv = (int)H[H_NDV]; h->total_rows = (int64_t)H[H_TOTROWS]; h->nnz = (int64_t)H[H_NNZ];
    h->str_off = (const uint32_t *)P(m, H[H_STRPOOL_OFF]);
    h->str_count = (int)H[H_STRPOOL_CNT];
    h->str_blob = P(m, H[H_STRPOOL_OFF]) + (size_t)(h->str_count + 1) * 4;
    h->gidtab = (const int32_t *)P(m, H[H_GIDTAB_OFF]);
    h->row_base = (const int64_t *)P(m, H[H_ROWBASE_OFF]);
    h->csr_data = (const uint32_t *)P(m, H[H_CSR_DATA_OFF]);
    h->csr_col = (const uint32_t *)P(m, H[H_CSR_COL_OFF]);
    h->row_ptr = (const int64_t *)P(m, H[H_ROWPTR_OFF]);
    h->supp = (const double *)P(m, H[H_SUPP_OFF]);
    h->pres = (const uint8_t *)P(m, H[H_PRES_OFF]);
    h->dvpool = (const int32_t *)P(m, H[H_DVPOOL_OFF]);
    h->kmap_key = (const uint64_t *)P(m, H[H_KMAP_OFF]);
    h->kmap_n = (int64_t)H[H_KMAP_N];
    h->kmap_val = (const int32_t *)(P(m, H[H_KMAP_OFF]) + (size_t)h->kmap_n * 8);
    h->twomap_key = (const uint64_t *)P(m, H[H_TWOMAP_OFF]);
    h->twomap_n = (int64_t)H[H_TWOMAP_N];
    h->twomap_val = (const int32_t *)(P(m, H[H_TWOMAP_OFF]) + (size_t)h->twomap_n * 8);
    h->twox_dir = (const int32_t *)P(m, H[H_TWOXDIR_OFF]);
    h->twox_pool = (const float *)P(m, H[H_TWOXPOOL_OFF]);
    h->errbuf[0] = '\0';

    /* cap OpenMP to physical cores unless the user pinned OMP_NUM_THREADS */
#ifdef _OPENMP
    const char *e = getenv("OMP_NUM_THREADS");
    int nthr = e ? atoi(e) : (omp_get_num_procs() / 2);
    if (nthr < 1) nthr = 1;
    kway_set_threads(nthr);
#endif
    return h;
}

void tensor_ip_free(void *hh)
{
    tip_t *h = (tip_t *)hh;
    if (!h) return;
    if (h->map) munmap(h->map, h->map_size);
    free(h);
}

int tensor_ip_set_threads(int n) { return kway_set_threads(n); }
const char *tensor_ip_error(void *hh) { tip_t *h = (tip_t *)hh; return h ? h->errbuf : ""; }

/* ---- string / map helpers ---- */
static inline int sid_eq(const tip_t *h, int sid, const char *s)
{
    if (sid < 0) return s[0] == '\0';
    uint32_t a = h->str_off[sid], b = h->str_off[sid + 1];
    size_t n = (size_t)(b - a);
    return strlen(s) == n && memcmp(h->str_blob + a, s, n) == 0;
}

static int find_gid(const tip_t *h, const char *rel, const char *jv)
{
    for (int g = 0; g < h->n_gid; g++) {
        const int32_t *r = h->gidtab + (size_t)g * 8;
        if (r[6] == 1 && sid_eq(h, r[0], rel) && sid_eq(h, r[1], jv))
            return g;
    }
    return -1;
}

static int find_dv(const tip_t *h, const char *dvar)
{
    for (int i = 0; i < h->n_dv; i++)
        if (sid_eq(h, h->dvpool[i], dvar)) return i;
    return -1;
}

static inline uint64_t pack_key(int gid, int dv, long bucket, int ismcv)
{
    return ((uint64_t)gid << 40) | ((uint64_t)dv << 28)
         | ((uint64_t)(bucket + BUCKET_BIAS) << 1) | (uint64_t)(ismcv & 1);
}

static int map_lookup(const uint64_t *keys, const int32_t *vals, int64_t n, uint64_t key)
{
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t m = (lo + hi) >> 1;
        if (keys[m] < key) lo = m + 1;
        else hi = m;
    }
    if (lo < n && keys[lo] == key) return vals[lo];
    return -1;
}

/* -------------------------------------------------------------------------- */
int tensor_ip_resolve(void *hh, const char *rel, const char *jv,
                      int pred_kind, const char *dvar, long bucket,
                      int *gid_out, long *kway_grow, int *jvc2_out, int *tworow_out)
{
    tip_t *h = (tip_t *)hh;
    int gid = find_gid(h, rel, jv);
    if (gid < 0) return 0;   /* not tensor-covered */
    const int32_t *G = h->gidtab + (size_t)gid * 8;
    long krow, tworow;
    if (pred_kind == 0) {
        krow = G[3];         /* kway unconstrained */
        tworow = G[4];       /* 2-way unconstrained */
    } else {
        int dv = find_dv(h, dvar);
        int ismcv = (pred_kind == 1) ? 1 : 0;
        if (dv < 0) { snprintf(h->errbuf, sizeof(h->errbuf), "unknown data_var '%s'", dvar); return -1; }
        uint64_t key = pack_key(gid, dv, bucket, ismcv);
        krow = map_lookup(h->kmap_key, h->kmap_val, h->kmap_n, key);
        tworow = map_lookup(h->twomap_key, h->twomap_val, h->twomap_n, key);
        /* CorrBound port: a key may be absent from one of the two pickles; that is
         * only an error if the member is actually used by a 2-way (tworow) or a
         * k>=3 (krow) product -- checked in tensor_ip_full (Python raises KeyError). */
        if (krow < 0 && tworow < 0) {
            snprintf(h->errbuf, sizeof(h->errbuf),
                     "missing map row %s.%s dv=%s bucket=%ld mcv=%d",
                     rel, jv, dvar, bucket, ismcv);
            return -1;
        }
    }
    *gid_out = gid;
    *kway_grow = krow < 0 ? -1 : h->row_base[gid] + krow;
    *jvc2_out = G[2];
    *tworow_out = (int)tworow;
    return 1;
}

/* ---- 2-way dot batch (float64 reduction of the float32 embeddings) ---- */
void tensor_ip_twoway(void *hh, int n_pairs, const int *jvc2,
                      const int *rowA, const int *rowB, double *out)
{
    tensor_ip_twoway2(hh, n_pairs, jvc2, rowA, jvc2, rowB, out);
}

/* CorrBound port: each member reads the embedding of ITS OWN join var class (as the
 * Python path does); ranks must agree (they do: one SVD rank per benchmark). */
void tensor_ip_twoway2(void *hh, int n_pairs, const int *jvcA, const int *rowA,
                       const int *jvcB, const int *rowB, double *out)
{
    tip_t *h = (tip_t *)hh;
    for (int i = 0; i < n_pairs; i++) {
        const int32_t *dirA = h->twox_dir + (size_t)jvcA[i] * 4;
        const int32_t *dirB = h->twox_dir + (size_t)jvcB[i] * 4;
        int rank = dirA[0] < dirB[0] ? dirA[0] : dirB[0];
        const float *a = h->twox_pool + (int64_t)dirA[2] + (int64_t)rowA[i] * dirA[0];
        const float *b = h->twox_pool + (int64_t)dirB[2] + (int64_t)rowB[i] * dirB[0];
        /* float32 x float32 is exact in float64; four float64 accumulators (the sum order is
         * the only difference to a sequential float64 loop, ~1e-16 relative) */
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(),
                s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int r = 0;
        for (; r + 16 <= rank; r += 16) {
            s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + r)),
                                                 _mm256_cvtps_pd(_mm_loadu_ps(b + r))));
            s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + r + 4)),
                                                 _mm256_cvtps_pd(_mm_loadu_ps(b + r + 4))));
            s2 = _mm256_add_pd(s2, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + r + 8)),
                                                 _mm256_cvtps_pd(_mm_loadu_ps(b + r + 8))));
            s3 = _mm256_add_pd(s3, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + r + 12)),
                                                 _mm256_cvtps_pd(_mm_loadu_ps(b + r + 12))));
        }
        __m256d sv = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        double lane[4];
        _mm256_storeu_pd(lane, sv);
        double acc = (lane[0] + lane[1]) + (lane[2] + lane[3]);
        for (; r < rank; r++) acc += (double)a[r] * (double)b[r];
        out[i] = acc;
    }
}

/* ---- supplement: prod supp[k][grow], 0 if any missing --- */
static void add_supplement(const tip_t *h, int n, const int *task_k,
                           const long *grows, double *out)
{
    for (int i = 0; i < n; i++) {
        int k = task_k[i];
        int64_t base = (int64_t)(k - 3) * h->total_rows;
        double s = 1.0; int ok = 1;
        for (int l = 0; l < k; l++) {
            long gr = grows[(size_t)i * KMAX + l];
            if (!h->pres[base + gr]) { ok = 0; break; }
            s *= h->supp[base + gr];
        }
        out[i] += ok ? s : 0.0;
    }
}

static int cmp_i64(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

/* lower_bound of key in sorted arr[0..n) */
static int64_t lbound_i64(const int64_t *arr, int64_t n, int64_t key)
{
    int64_t lo = 0, hi = n;
    while (lo < hi) { int64_t m = (lo + hi) >> 1; if (arr[m] < key) lo = m + 1; else hi = m; }
    return lo;
}

/* Column chunk of the dense kernel: the per-thread scratch (n_slots rows of `chunk` f64) stays
 * within SCRATCH_BUDGET, there are >= 2 chunks per thread, and the number of chunks is a multiple
 * of the thread count when D allows (equal work per thread). Multiple of 16 (the kernel unroll). */
static int64_t choose_chunk(int64_t D, int n_slots, int nthr)
{
    if (nthr < 1) nthr = 1;
    int64_t ch = SCRATCH_BUDGET / (8 * (int64_t)(n_slots > 0 ? n_slots : 1));
    int64_t par = (D + 2 * nthr - 1) / (2 * nthr);
    if (par < ch) ch = par;
    if (ch < 64) ch = 64;
    int64_t nch = (D + ch - 1) / ch;
    nch = ((nch + nthr - 1) / nthr) * nthr;            /* round the chunk count up to k * nthr */
    ch = (D + nch - 1) / nch;
    ch = (ch + 15) & ~(int64_t)15;
    if (ch > 8192) ch = 8192;
    return ch;
}

/* ---- k>=3 batch (== FastKwayIP.run: dense fused + sparse leader-probe + supp) ---- */
void tensor_ip_kway(void *hh, int n_tasks, const int *task_k,
                    const long *task_grows, double *out)
{
    tip_t *h = (tip_t *)hh;
    if (n_tasks <= 0) return;

    int *dense_idx = (int *)malloc(sizeof(int) * n_tasks);
    int *sparse_idx = (int *)malloc(sizeof(int) * n_tasks);
    int nd = 0, nsp = 0;
    for (int i = 0; i < n_tasks; i++) {
        int k = task_k[i];
        int64_t mn = INT64_MAX;
        for (int l = 0; l < k; l++) {
            long gr = task_grows[(size_t)i * KMAX + l];
            int64_t nnz = h->row_ptr[gr + 1] - h->row_ptr[gr];
            if (nnz < mn) mn = nnz;
        }
        if (mn >= T_SPARSE) dense_idx[nd++] = i; else sparse_idx[nsp++] = i;
    }

    /* ---- DENSE: distinct global rows -> fused densify+alpha ---- */
    if (nd > 0) {
        int64_t cap = 0;
        for (int t = 0; t < nd; t++) cap += task_k[dense_idx[t]];
        int64_t *gv = (int64_t *)malloc(sizeof(int64_t) * cap);
        int64_t m = 0;
        for (int t = 0; t < nd; t++) {
            int i = dense_idx[t], k = task_k[i];
            for (int l = 0; l < k; l++) gv[m++] = task_grows[(size_t)i * KMAX + l];
        }
        qsort(gv, m, sizeof(int64_t), cmp_i64);
        int64_t nu = 0;
        for (int64_t j = 0; j < m; j++)
            if (nu == 0 || gv[j] != gv[nu - 1]) gv[nu++] = gv[j];   /* unique in place */
        int64_t *row_ids = gv;   /* first nu entries are the sorted distinct rows */

        int32_t *trows = (int32_t *)calloc((size_t)nd * KMAX, sizeof(int32_t));
        int32_t *tk = (int32_t *)malloc(sizeof(int32_t) * nd);
        for (int t = 0; t < nd; t++) {
            int i = dense_idx[t], k = task_k[i];
            tk[t] = k;
            for (int l = 0; l < k; l++) {
                long gr = task_grows[(size_t)i * KMAX + l];
                trows[(size_t)t * KMAX + l] = (int32_t)lbound_i64(row_ids, nu, gr);
            }
        }
        double *od = (double *)malloc(sizeof(double) * nd);
        int nthr = 1;
#ifdef _OPENMP
        nthr = omp_get_max_threads();
#endif
        int64_t ch = choose_chunk(h->D, (int)nu, nthr);
        kway_alpha_fused_task(h->csr_data, h->csr_col, h->row_ptr, row_ids,
                              (int32_t)nu, h->D, trows, tk, (int32_t)nd, KMAX,
                              NULL, 0, NULL, 0, ch, od);
        for (int t = 0; t < nd; t++) out[dense_idx[t]] = od[t];
        free(od); free(tk); free(trows); free(gv);
    }

    /* ---- SPARSE: leader-probe over the global CSR ---- */
    if (nsp > 0) {
        int32_t *trows = (int32_t *)calloc((size_t)nsp * KMAX, sizeof(int32_t));
        int32_t *tk = (int32_t *)malloc(sizeof(int32_t) * nsp);
        for (int t = 0; t < nsp; t++) {
            int i = sparse_idx[t], k = task_k[i];
            tk[t] = k;
            for (int l = 0; l < k; l++)
                trows[(size_t)t * KMAX + l] = (int32_t)task_grows[(size_t)i * KMAX + l];
        }
        double *osp = (double *)malloc(sizeof(double) * nsp);
        kway_ip_batch_d32c32(h->csr_data, h->csr_col, h->row_ptr, tk, trows, osp, nsp);
        for (int t = 0; t < nsp; t++) out[sparse_idx[t]] = osp[t];
        free(osp); free(tk); free(trows);
    }

    add_supplement(h, n_tasks, task_k, task_grows, out);
    free(dense_idx); free(sparse_idx);
}

/* -------------------------------------------------------------------------- */
/* Candidate degree-vector rows (CorrBound "all" tensor variant).
 *
 * Every member (alias, join column) carries a list of candidate rows: one per predicate of
 * its relation (MCV row / histogram-bucket row; a predicate without a row = unconstrained)
 * plus the unconstrained row. Each candidate combination of a relation subset yields an upper
 * bound, and the subset's value is the MIN over all combinations (== CompressedTensor
 * variant "all"). With one candidate per member (the most selective predicate) this is the
 * previous single-row path. Candidates resolving to the same rows are merged (the min is
 * unchanged). A candidate whose row is missing from a pickle is an error only if a product
 * uses it (the Python path raises KeyError there). */
typedef struct { int covered; int gid; int jvc2; int c0; int nc; } mres_t;   /* member */
typedef struct { long grow; int tworow; int bad_dv; } cres_t;                  /* candidate */

/* growable task buffers */
typedef struct {
    int n, cap;
    int *jvcA, *rowA, *jvcB, *rowB, *ent;         /* 2-way */
} two_buf_t;
typedef struct {
    int n, cap;
    int *tk; long *grows; int *ent;                /* k >= 3 */
} k_buf_t;

static int two_push(two_buf_t *b, int jA, int rA, int jB, int rB, int e)
{
    if (b->n == b->cap) {
        int nc = b->cap ? 2 * b->cap : 256;
        int *p1 = realloc(b->jvcA, sizeof(int) * nc), *p2 = realloc(b->rowA, sizeof(int) * nc);
        if (p1) b->jvcA = p1;
        if (p2) b->rowA = p2;
        int *p3 = realloc(b->jvcB, sizeof(int) * nc), *p4 = realloc(b->rowB, sizeof(int) * nc);
        if (p3) b->jvcB = p3;
        if (p4) b->rowB = p4;
        int *p5 = realloc(b->ent, sizeof(int) * nc);
        if (p5) b->ent = p5;
        if (!p1 || !p2 || !p3 || !p4 || !p5) return -1;
        b->cap = nc;
    }
    b->jvcA[b->n] = jA; b->rowA[b->n] = rA; b->jvcB[b->n] = jB; b->rowB[b->n] = rB; b->ent[b->n] = e;
    b->n++;
    return 0;
}

static int k_push(k_buf_t *b, int k, const long *g, int e)
{
    if (b->n == b->cap) {
        int nc = b->cap ? 2 * b->cap : 256;
        int *p1 = realloc(b->tk, sizeof(int) * nc);
        if (p1) b->tk = p1;
        long *p2 = realloc(b->grows, sizeof(long) * (size_t)nc * KMAX);
        if (p2) b->grows = p2;
        int *p3 = realloc(b->ent, sizeof(int) * nc);
        if (p3) b->ent = p3;
        if (!p1 || !p2 || !p3) return -1;
        b->cap = nc;
    }
    b->tk[b->n] = k;
    for (int l = 0; l < KMAX; l++) b->grows[(size_t)b->n * KMAX + l] = (l < k) ? g[l] : 0;
    b->ent[b->n] = e;
    b->n++;
    return 0;
}

int tensor_ip_full_cand(void *hh, int n_members,
                        const int *mem_pool, const char **mem_rel, const char **mem_jv,
                        const int *mem_ncand, const int *cand_kind, const char **cand_dv,
                        const long *cand_bucket,
                        int out_cap, int *out_pool, int *out_k, int *out_mem,
                        double *out_est, int *n_out, long *n_ips)
{
    tip_t *h = (tip_t *)hh;
    *n_out = 0;
    if (n_ips) { n_ips[0] = 0; n_ips[1] = 0; n_ips[2] = 0; }
    h->errbuf[0] = '\0';
    if (n_members <= 0) return 0;

    int n_cand_in = 0;
    for (int i = 0; i < n_members; i++) n_cand_in += mem_ncand[i];

    mres_t *mr = (mres_t *)calloc((size_t)n_members, sizeof(mres_t));
    cres_t *cr = (cres_t *)calloc((size_t)(n_cand_in > 0 ? n_cand_in : 1), sizeof(cres_t));
    int maxpool = 0;
    for (int i = 0; i < n_members; i++) if (mem_pool[i] > maxpool) maxpool = mem_pool[i];
    int *pcount = (int *)calloc((size_t)maxpool + 1, sizeof(int));
    int *pm = (int *)malloc(sizeof(int) * n_members);   /* covered member ids of a pool */
    two_buf_t tb = {0};
    k_buf_t kb = {0};
    int rc_ret = 0, ne = 0;
    long n_cand_used = 0;
    if (!mr || !cr || !pcount || !pm) { snprintf(h->errbuf, sizeof(h->errbuf), "out of memory"); rc_ret = -4; goto done; }

    /* 1. resolve members (gid) and their candidates (rows); merge duplicate candidates */
    for (int i = 0, c_in = 0; i < n_members; c_in += mem_ncand[i], i++) {
        int gid = find_gid(h, mem_rel[i], mem_jv[i]);
        mr[i].covered = gid >= 0;
        mr[i].gid = gid;
        mr[i].c0 = c_in;
        mr[i].nc = 0;
        if (gid < 0) continue;                        /* not tensor-covered */
        const int32_t *G = h->gidtab + (size_t)gid * 8;
        mr[i].jvc2 = G[2];
        for (int c = c_in; c < c_in + mem_ncand[i]; c++) {
            long krow, tworow; int bad = 0;
            if (cand_kind[c] == 0) {
                krow = G[3];                          /* k-way unconstrained */
                tworow = G[4];                        /* 2-way unconstrained */
            } else {
                int dv = find_dv(h, cand_dv[c]);
                if (dv < 0) { krow = -1; tworow = -1; bad = 1; }
                else {
                    uint64_t key = pack_key(gid, dv, cand_bucket[c], cand_kind[c] == 1);
                    krow = map_lookup(h->kmap_key, h->kmap_val, h->kmap_n, key);
                    tworow = map_lookup(h->twomap_key, h->twomap_val, h->twomap_n, key);
                }
            }
            cres_t x = { krow < 0 ? -1 : h->row_base[gid] + krow, (int)tworow, bad };
            int dup = 0;
            for (int j = c_in; j < c_in + mr[i].nc; j++)
                if (cr[j].grow == x.grow && cr[j].tworow == x.tworow && cr[j].bad_dv == x.bad_dv) { dup = 1; break; }
            if (!dup) cr[c_in + mr[i].nc++] = x;      /* compact in place (j <= c) */
        }
        if (mr[i].nc == 0) {
            snprintf(h->errbuf, sizeof(h->errbuf), "member %d (%s.%s) has no candidate row", i, mem_rel[i], mem_jv[i]);
            rc_ret = -2; goto done;
        }
        n_cand_used += mr[i].nc;
        pcount[mem_pool[i]]++;
    }

    /* 2. enumerate: n = 2 first (2-way), then 3,4,5 (k>=3) -- the fast_fetch assembly order;
     *    per subset, the cross product of the members' candidate lists */
    for (int n = 2; n <= 5; n++) {
        for (int pid = 0; pid <= maxpool; pid++) {
            if (pcount[pid] < n) continue;
            int pn = 0;
            for (int i = 0; i < n_members; i++)
                if (mr[i].covered && mem_pool[i] == pid) pm[pn++] = i;
            int idx[KMAX];
            for (int j = 0; j < n; j++) idx[j] = j;
            while (1) {
                if (ne >= out_cap) { snprintf(h->errbuf, sizeof(h->errbuf), "out_cap overflow"); rc_ret = -4; goto done; }
                int e = ne++;
                out_pool[e] = pid; out_k[e] = n;
                for (int l = 0; l < KMAX; l++) out_mem[(size_t)e * KMAX + l] = -1;
                for (int l = 0; l < n; l++) out_mem[(size_t)e * KMAX + l] = pm[idx[l]];
                out_est[e] = INFINITY;
                const mres_t *M[KMAX];
                for (int l = 0; l < n; l++) M[l] = &mr[pm[idx[l]]];
                int ci[KMAX] = {0};                   /* candidate odometer */
                while (1) {
                    const cres_t *C[KMAX];
                    for (int l = 0; l < n; l++) C[l] = &cr[M[l]->c0 + ci[l]];
                    for (int l = 0; l < n; l++) {
                        if (C[l]->bad_dv) {
                            snprintf(h->errbuf, sizeof(h->errbuf), "unknown data_var for member %d", pm[idx[l]]);
                            rc_ret = -2; goto done;
                        }
                    }
                    if (n == 2) {
                        if (C[0]->tworow < 0 || C[1]->tworow < 0) {
                            snprintf(h->errbuf, sizeof(h->errbuf), "2-way row missing for member %d/%d", pm[idx[0]], pm[idx[1]]);
                            rc_ret = -2; goto done;
                        }
                        /* each member reads the embedding of its own join var class */
                        if (two_push(&tb, M[0]->jvc2, C[0]->tworow, M[1]->jvc2, C[1]->tworow, e) != 0) {
                            snprintf(h->errbuf, sizeof(h->errbuf), "out of memory"); rc_ret = -4; goto done;
                        }
                    } else {
                        long g[KMAX];
                        for (int l = 0; l < n; l++) {
                            if (C[l]->grow < 0) {
                                snprintf(h->errbuf, sizeof(h->errbuf), "k-way row missing for member %d", pm[idx[l]]);
                                rc_ret = -2; goto done;
                            }
                            g[l] = C[l]->grow;
                        }
                        if (k_push(&kb, n, g, e) != 0) {
                            snprintf(h->errbuf, sizeof(h->errbuf), "out of memory"); rc_ret = -4; goto done;
                        }
                    }
                    int l = n - 1;                    /* advance the odometer */
                    while (l >= 0 && ++ci[l] == M[l]->nc) { ci[l] = 0; l--; }
                    if (l < 0) break;
                }
                /* advance the member combination */
                int j = n - 1;
                while (j >= 0 && idx[j] == pn - n + j) j--;
                if (j < 0) break;
                idx[j]++;
                for (int t = j + 1; t < n; t++) idx[t] = idx[t - 1] + 1;
            }
        }
    }

    /* 3. compute the batches (one 2-way batch, one k>=3 batch), 4. min per subset */
    if (tb.n > 0) {
        double *ov = (double *)malloc(sizeof(double) * tb.n);
        if (!ov) { snprintf(h->errbuf, sizeof(h->errbuf), "out of memory"); rc_ret = -4; goto done; }
        tensor_ip_twoway2(hh, tb.n, tb.jvcA, tb.rowA, tb.jvcB, tb.rowB, ov);
        for (int i = 0; i < tb.n; i++) if (ov[i] < out_est[tb.ent[i]]) out_est[tb.ent[i]] = ov[i];
        free(ov);
    }
    if (kb.n > 0) {
        double *ov = (double *)malloc(sizeof(double) * kb.n);
        if (!ov) { snprintf(h->errbuf, sizeof(h->errbuf), "out of memory"); rc_ret = -4; goto done; }
        tensor_ip_kway(hh, kb.n, kb.tk, kb.grows, ov);
        for (int i = 0; i < kb.n; i++) if (ov[i] < out_est[kb.ent[i]]) out_est[kb.ent[i]] = ov[i];
        free(ov);
    }
    *n_out = ne;
    if (n_ips) { n_ips[0] = tb.n; n_ips[1] = kb.n; n_ips[2] = n_cand_used; }

done:
    free(tb.jvcA); free(tb.rowA); free(tb.jvcB); free(tb.rowB); free(tb.ent);
    free(kb.tk); free(kb.grows); free(kb.ent);
    free(pm); free(pcount); free(cr); free(mr);
    return rc_ret;
}

/* Single-candidate entry (one row per member: its most selective predicate or unconstrained). */
int tensor_ip_full(void *hh, int n_members,
                   const int *mem_pool, const char **mem_rel, const char **mem_jv,
                   const int *mem_kind, const char **mem_dv, const long *mem_bucket,
                   int out_cap, int *out_pool, int *out_k, int *out_mem,
                   double *out_est, int *n_out)
{
    int *one = (int *)malloc(sizeof(int) * (n_members > 0 ? n_members : 1));
    if (!one) return -4;
    for (int i = 0; i < n_members; i++) one[i] = 1;
    int rc = tensor_ip_full_cand(hh, n_members, mem_pool, mem_rel, mem_jv, one, mem_kind, mem_dv,
                                 mem_bucket, out_cap, out_pool, out_k, out_mem, out_est, n_out, NULL);
    free(one);
    return rc;
}
