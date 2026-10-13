/*
 * ckernel.c — batched CorrBound k-way generalized inner product.
 *
 *   IP_k(i_1..i_k) = sum_j  prod_{l=1}^{k} X^(l)[i_l, j]
 *
 * over sparse count rows stored in ONE global CSR (data, col indices, int64 row
 * offsets).  The whole task batch is processed in a single GIL-free call with
 * OpenMP over tasks (no shared writes: thread i owns out[i]).
 *
 * Algorithm — "leader probe" k-way sparse intersection:
 *   Per task the k rows are sorted ascending by nnz.  The sparsest row is the
 *   LEADER; we walk its (col,val) entries and, for each, probe the remaining
 *   k-1 rows (ascending nnz, so the most selective/cheapest first) for that
 *   column via a monotone galloping cursor.  The moment a target lacks the
 *   column we bail (the product is zero there).
 *
 * SOUNDNESS — round toward +infinity (upper bound).
 *   The IP feeds a cardinality UPPER bound (via log2), so a computed value must
 *   never fall BELOW the true integer.  Counts widen exactly to double (uint16
 *   and uint32 are < 2^53), but a k-way product and the column sum can exceed
 *   2^53 (esp. without predicates -> full unconstrained degree
 *   vectors -> very large counts).  There float64 round-to-nearest can round
 *   DOWN.  We therefore set the per-thread FP rounding mode to
 *   FE_UPWARD for the whole accumulation: every multiply and add then rounds up,
 *   so the result is >= the exact integer.  Below 2^53 every op is exact, so
 *   round-up is a no-op and results stay bit-identical to the reference.
 *   Requires -frounding-math so the compiler honours the dynamic rounding mode.
 *
 * Data/col widths are generated from one template so no value is ever truncated:
 *   kway_ip_batch_d16c16 : uint16 data, uint16 col  (stats, D=15000)
 *   kway_ip_batch_d16c32 : uint16 data, uint32 col  (joblight, D=250000)
 *   kway_ip_batch_d32c32 : uint32 data, uint32 col  (used by tensor_ip.c)
 *
 * Build: build.sh (gcc -O3 -march=native -funroll-loops -fopenmp
 * -mno-avx512f -fno-tree-vectorize -frounding-math -shared -fPIC).
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <fenv.h>
#ifdef USE_OMP
#include <omp.h>
#endif

#pragma STDC FENV_ACCESS ON

#define KMAX 5

/* Thread controls (memory-latency bound: peaks at physical cores, regresses
 * ~6x under SMT, so the wrapper caps to physical cores by default). */
int kway_set_threads(int n)
{
#ifdef USE_OMP
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

/* Generate a (gallop, per-task, batch) triple for a (data,col) width pair. */
#define GEN_KWAY(SUF, DATAT, COLT)                                              \
                                                                               \
/* Advance cursor *pp over sorted col[] (length n) to the first index whose    \
 * column is >= `c`, via exponential (galloping) + binary probe. Forward-only. \
 * Returns 1 iff col[result] == c. */                                          \
static inline int gallop_to_##SUF(const COLT *__restrict col, int n,           \
                                  int *__restrict pp, unsigned c)              \
{                                                                              \
    int p = *pp;                                                              \
    if (p >= n) return 0;                                                     \
    if ((unsigned)col[p] >= c) { *pp = p; return (unsigned)col[p] == c; }     \
    int lo = p, step = 1, hi = p + 1;                                        \
    while (hi < n && (unsigned)col[hi] < c) { lo = hi; step <<= 1; hi = p + step; } \
    if (hi > n) hi = n;                                                       \
    while (lo + 1 < hi) {                                                     \
        int mid = (lo + hi) >> 1;                                             \
        if ((unsigned)col[mid] < c) lo = mid; else hi = mid;                 \
    }                                                                        \
    *pp = hi;                                                                 \
    return (hi < n && (unsigned)col[hi] == c);                               \
}                                                                            \
                                                                             \
/* One IP.  All float64 arithmetic here runs under the caller's FE_UPWARD     \
 * rounding mode, so the returned value is >= the exact integer IP. */        \
static inline double kway_one_##SUF(                                         \
    const DATAT *__restrict data, const COLT *__restrict col,                \
    const int64_t *__restrict row_ptr, const int32_t *__restrict rids, int k)\
{                                                                            \
    const COLT  *cptr[KMAX];                                                 \
    const DATAT *dptr[KMAX];                                                 \
    int nnz[KMAX];                                                           \
    for (int l = 0; l < k; l++) {                                            \
        int64_t r = rids[l], s = row_ptr[r], e = row_ptr[r + 1];             \
        cptr[l] = col + s; dptr[l] = data + s; nnz[l] = (int)(e - s);        \
        if (nnz[l] == 0) return 0.0;                                         \
    }                                                                        \
    int ord[KMAX];                                                           \
    for (int l = 0; l < k; l++) ord[l] = l;                                  \
    for (int a = 1; a < k; a++) {   /* insertion sort ascending by nnz */    \
        int x = ord[a], j = a - 1;                                           \
        while (j >= 0 && nnz[ord[j]] > nnz[x]) { ord[j + 1] = ord[j]; j--; } \
        ord[j + 1] = x;                                                      \
    }                                                                        \
    const int lead = ord[0];                                                 \
    const COLT  *lc = cptr[lead];                                            \
    const DATAT *ld = dptr[lead];                                            \
    const int ln = nnz[lead];                                                \
    if (k == 2) {                                                            \
        const int t = ord[1];                                               \
        const COLT *tc = cptr[t]; const DATAT *td = dptr[t]; const int tn = nnz[t]; \
        int p = 0; double acc = 0.0;                                        \
        for (int i = 0; i < ln; i++) {                                      \
            unsigned c = lc[i];                                            \
            if (gallop_to_##SUF(tc, tn, &p, c))                            \
                acc += (double)ld[i] * (double)td[p];                      \
            if (p >= tn) break;                                            \
        }                                                                  \
        return acc;                                                        \
    }                                                                       \
    int cur[KMAX];                                                          \
    for (int l = 1; l < k; l++) cur[l] = 0;                                 \
    double acc = 0.0;                                                       \
    for (int i = 0; i < ln; i++) {                                          \
        unsigned c = lc[i];                                                 \
        double prod = (double)ld[i];                                        \
        int hit = 1;                                                        \
        for (int l = 1; l < k; l++) {                                       \
            int t = ord[l];                                                 \
            if (gallop_to_##SUF(cptr[t], nnz[t], &cur[l], c))               \
                prod *= (double)dptr[t][cur[l]];                            \
            else { hit = 0; break; }                                        \
        }                                                                   \
        if (hit) acc += prod;                                               \
    }                                                                       \
    return acc;                                                             \
}                                                                           \
                                                                            \
void kway_ip_batch_##SUF(                                                    \
    const DATAT *__restrict data, const COLT *__restrict col,               \
    const int64_t *__restrict row_ptr, const int32_t *__restrict task_k,    \
    const int32_t *__restrict task_rows, double *__restrict out,            \
    int64_t n_tasks)                                                        \
{                                                                           \
    /* Round toward +inf per thread so out[i] >= exact integer IP (sound    \
     * upper bound); restore the caller's mode afterwards. Chunk 1: a       \
     * per-query batch has only tens to hundreds of tasks. */               \
    _Pragma("omp parallel")                                                 \
    {                                                                       \
        int _rnd = fegetround();                                            \
        fesetround(FE_UPWARD);                                              \
        _Pragma("omp for schedule(dynamic, 1)")                            \
        for (int64_t i = 0; i < n_tasks; i++)                              \
            out[i] = kway_one_##SUF(data, col, row_ptr,                     \
                                    task_rows + i * KMAX, (int)task_k[i]);  \
        fesetround(_rnd);                                                   \
    }                                                                       \
}

GEN_KWAY(d16c16, uint16_t, uint16_t)
GEN_KWAY(d16c32, uint16_t, uint32_t)
GEN_KWAY(d32c32, uint32_t, uint32_t)

#undef GEN_KWAY

/* --------------------------------------------------------------------------
 * Dense-alpha kernel: for DENSE tasks (no sparse member to drive on), stream
 * a fused AVX2 product-reduce over pre-materialized dense f64 rows.  Rows are
 * materialized ONCE into rowbuf (n_rows x D, row-major); each task names its k
 * rows by index.  Round toward +inf per thread (sound upper bound).
 *   rowbuf   : (n_rows*D) f64, row r at rowbuf + r*D
 *   trows    : (n_tasks*KMAX) int32 row indices
 *   tk       : (n_tasks) int32 arity
 * ------------------------------------------------------------------------ */
#include <immintrin.h>

static inline double hsum256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

/* 4 x uint32 -> 4 x f64. _mm256_cvtepi32_pd is the signed convert; EXACT for
 * counts < 2^31 (STATS/JOBlight counts are far below). Widen only inside the FMA so the
 * resident dense buffers stay uint32 (4B) -> half the memory bandwidth of f64. */
static inline __m256d load_u32x4_as_pd(const uint32_t *p) {
    return _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i *)p));
}

static inline __m256d load_u16x4_as_pd(const uint16_t *p) {
    uint64_t u; memcpy(&u, p, 8);
    __m128i v = _mm_cvtepu16_epi32(_mm_cvtsi64_si128((long long)u));
    return _mm256_cvtepi32_pd(v);
}

/* uint16 arena variants (half the bandwidth of uint32; used when every dense
 * row's max count < 65536, which holds for the movie_id pool). materialize
 * narrows uint32 source counts to uint16 (caller guarantees they fit). */
void materialize_dense_rows_u16(const uint32_t *__restrict sp_data,
                                const uint32_t *__restrict sp_col,
                                const int64_t *__restrict sp_indptr,
                                const int64_t *__restrict row_ids,
                                int32_t n_rows, int64_t D,
                                uint16_t *__restrict dense_out)
{
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t r = 0; r < n_rows; r++) {
        uint16_t *dst = dense_out + (int64_t)r * D;
        memset(dst, 0, (size_t)D * sizeof(uint16_t));
        int64_t s = sp_indptr[row_ids[r]], e = sp_indptr[row_ids[r] + 1];
        for (int64_t t = s; t < e; t++) dst[sp_col[t]] = (uint16_t)sp_data[t];
    }
}

void kway_alpha_batch_u16(const uint16_t *__restrict rowbuf, int64_t D,
                          const int32_t *__restrict trows, const int32_t *__restrict tk,
                          int32_t n_tasks, int32_t kmax, double *__restrict out)
{
    #pragma omp parallel
    {
        int _rnd = fegetround();
        fesetround(FE_UPWARD);
        #pragma omp for schedule(dynamic, 1)
        for (int32_t i = 0; i < n_tasks; i++) {
            int k = tk[i];
            const int32_t *rr = trows + (int64_t)i * kmax;
            const uint16_t *r0 = rowbuf + (int64_t)rr[0] * D;
            __m256d acc = _mm256_setzero_pd();
            int64_t j = 0;
            for (; j + 4 <= D; j += 4) {
                __m256d p = load_u16x4_as_pd(r0 + j);
                for (int l = 1; l < k; l++)
                    p = _mm256_mul_pd(p, load_u16x4_as_pd(rowbuf + (int64_t)rr[l] * D + j));
                acc = _mm256_add_pd(acc, p);
            }
            double s = hsum256(acc);
            for (; j < D; j++) {
                double p = r0[j];
                for (int l = 1; l < k; l++) p *= rowbuf[(int64_t)rr[l] * D + j];
                s += p;
            }
            out[i] = s;
        }
        fesetround(_rnd);
    }
}

/* D-slice-parallel dense-alpha: parallelize over COLUMN chunks (not tasks) so a
 * small per-query batch (~16 IPs) still saturates all cores. Each thread owns a
 * private partial-sum vector; a round-up critical reduction combines them. Sound
 * (FE_UPWARD on every op incl. the reduction). */
#define GEN_ALPHA_DSLICE(SUF, T)                                                \
void kway_alpha_dslice_##SUF(const T *__restrict rowbuf, int64_t D,             \
                             const int32_t *__restrict trows,                   \
                             const int32_t *__restrict tk,                      \
                             int32_t n_tasks, int32_t kmax, double *__restrict out) \
{                                                                              \
    for (int32_t i = 0; i < n_tasks; i++) out[i] = 0.0;                        \
    const int64_t CH = 8192;                                                   \
    _Pragma("omp parallel")                                                    \
    {                                                                          \
        int _rnd = fegetround(); fesetround(FE_UPWARD);                        \
        double *loc = (double *)calloc((size_t)n_tasks, sizeof(double));       \
        _Pragma("omp for schedule(dynamic, 1) nowait")                         \
        for (int64_t c = 0; c < D; c += CH) {                                  \
            int64_t end = (c + CH < D) ? c + CH : D;                           \
            for (int32_t i = 0; i < n_tasks; i++) {                            \
                int k = tk[i];                                                 \
                const int32_t *rr = trows + (int64_t)i * kmax;                 \
                const T *r0 = rowbuf + (int64_t)rr[0] * D;                     \
                __m256d acc = _mm256_setzero_pd();                            \
                int64_t j = c;                                                 \
                for (; j + 4 <= end; j += 4) {                                 \
                    __m256d p = load_##SUF##x4_as_pd(r0 + j);                  \
                    for (int l = 1; l < k; l++)                                \
                        p = _mm256_mul_pd(p, load_##SUF##x4_as_pd(rowbuf + (int64_t)rr[l]*D + j)); \
                    acc = _mm256_add_pd(acc, p);                              \
                }                                                             \
                double s = hsum256(acc);                                      \
                for (; j < end; j++) { double p = r0[j];                      \
                    for (int l = 1; l < k; l++) p *= rowbuf[(int64_t)rr[l]*D + j]; s += p; } \
                loc[i] += s;                                                   \
            }                                                                 \
        }                                                                     \
        _Pragma("omp critical")                                               \
        { for (int32_t i = 0; i < n_tasks; i++) out[i] += loc[i]; }            \
        free(loc); fesetround(_rnd);                                          \
    }                                                                          \
}
GEN_ALPHA_DSLICE(u16, uint16_t)
GEN_ALPHA_DSLICE(u32, uint32_t)
#undef GEN_ALPHA_DSLICE

/* Tiled densify: parallelize over (row x col-chunk) TILES rather than rows, so a
 * pool with only ~5 distinct dense rows still saturates all cores (the per-row
 * loop below leaves 19/24 cores idle). Each tile memsets its arena sub-range and
 * scatters the CSR entries in that column window (col is sorted per row -> one
 * lower_bound + forward scan). Disjoint tiles -> no shared writes. */
#define GEN_MATERIALIZE_TILED(SUF, T)                                            \
void materialize_dense_rows_##SUF##_tiled(                                       \
        const uint32_t *__restrict sp_data, const uint32_t *__restrict sp_col,   \
        const int64_t *__restrict sp_indptr, const int64_t *__restrict row_ids,  \
        int32_t n_rows, int64_t D, T *__restrict dense_out)                      \
{                                                                                \
    const int64_t CH = 16384;                                                    \
    const int64_t nchunks = (D + CH - 1) / CH;                                   \
    const int64_t ntiles = (int64_t)n_rows * nchunks;                            \
    _Pragma("omp parallel for schedule(dynamic, 1)")                             \
    for (int64_t tile = 0; tile < ntiles; tile++) {                             \
        int64_t r = tile / nchunks, ci = tile % nchunks;                        \
        int64_t c0 = ci * CH, c1 = (c0 + CH < D) ? c0 + CH : D;                 \
        T *dst = dense_out + r * D;                                             \
        memset(dst + c0, 0, (size_t)(c1 - c0) * sizeof(T));                     \
        int64_t s = sp_indptr[row_ids[r]], e = sp_indptr[row_ids[r] + 1];       \
        int64_t lo = s, hi = e;   /* lower_bound of c0 in sp_col[s..e) */       \
        while (lo < hi) { int64_t m = (lo + hi) >> 1;                            \
            if ((int64_t)sp_col[m] < c0) lo = m + 1; else hi = m; }             \
        for (int64_t t = lo; t < e && (int64_t)sp_col[t] < c1; t++)             \
            dst[sp_col[t]] = (T)sp_data[t];                                     \
    }                                                                            \
}
GEN_MATERIALIZE_TILED(u16, uint16_t)
GEN_MATERIALIZE_TILED(u32, uint32_t)
#undef GEN_MATERIALIZE_TILED

/* Multi-accumulator dense-alpha (D-slice parallel). Identical result to
 * kway_alpha_dslice_*, but the per-task column reduction uses FOUR independent
 * SIMD accumulators (16-wide unroll) instead of one. The single-accumulator
 * version is bound by the loop-carried vaddpd latency (~4 cyc) of `acc+=p`, which
 * is why it only saturated under SMT (2 hwthreads/core hid the latency). Four
 * accumulators expose enough ILP to hide it on the physical cores -> no SMT
 * oversubscription needed. Sound: each accumulator rounds up over a disjoint
 * column subset, combined round-up -> result >= exact integer IP. */
#define GEN_ALPHA_MAC(SUF, T)                                                    \
void kway_alpha_dslice_mac_##SUF(const T *__restrict rowbuf, int64_t D,          \
                             const int32_t *__restrict trows,                    \
                             const int32_t *__restrict tk,                       \
                             int32_t n_tasks, int32_t kmax, double *__restrict out) \
{                                                                                \
    for (int32_t i = 0; i < n_tasks; i++) out[i] = 0.0;                         \
    const int64_t CH = 8192;                                                     \
    _Pragma("omp parallel")                                                      \
    {                                                                            \
        int _rnd = fegetround(); fesetround(FE_UPWARD);                          \
        double *loc = (double *)calloc((size_t)n_tasks, sizeof(double));         \
        _Pragma("omp for schedule(dynamic, 1) nowait")                          \
        for (int64_t c = 0; c < D; c += CH) {                                    \
            int64_t end = (c + CH < D) ? c + CH : D;                            \
            for (int32_t i = 0; i < n_tasks; i++) {                             \
                int k = tk[i];                                                   \
                const int32_t *rr = trows + (int64_t)i * kmax;                   \
                const T *r0 = rowbuf + (int64_t)rr[0] * D;                       \
                __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(),      \
                        a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();      \
                int64_t j = c;                                                   \
                for (; j + 16 <= end; j += 16) {                                 \
                    __m256d p0 = load_##SUF##x4_as_pd(r0 + j),                   \
                            p1 = load_##SUF##x4_as_pd(r0 + j + 4),               \
                            p2 = load_##SUF##x4_as_pd(r0 + j + 8),               \
                            p3 = load_##SUF##x4_as_pd(r0 + j + 12);              \
                    for (int l = 1; l < k; l++) {                               \
                        const T *rl = rowbuf + (int64_t)rr[l] * D + j;           \
                        p0 = _mm256_mul_pd(p0, load_##SUF##x4_as_pd(rl));        \
                        p1 = _mm256_mul_pd(p1, load_##SUF##x4_as_pd(rl + 4));    \
                        p2 = _mm256_mul_pd(p2, load_##SUF##x4_as_pd(rl + 8));    \
                        p3 = _mm256_mul_pd(p3, load_##SUF##x4_as_pd(rl + 12));   \
                    }                                                           \
                    a0 = _mm256_add_pd(a0, p0); a1 = _mm256_add_pd(a1, p1);      \
                    a2 = _mm256_add_pd(a2, p2); a3 = _mm256_add_pd(a3, p3);      \
                }                                                               \
                a0 = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)); \
                double s = hsum256(a0);                                          \
                for (; j + 4 <= end; j += 4) {                                   \
                    __m256d p = load_##SUF##x4_as_pd(r0 + j);                    \
                    for (int l = 1; l < k; l++)                                  \
                        p = _mm256_mul_pd(p, load_##SUF##x4_as_pd(rowbuf + (int64_t)rr[l]*D + j)); \
                    s += hsum256(p);                                             \
                }                                                               \
                for (; j < end; j++) { double p = r0[j];                        \
                    for (int l = 1; l < k; l++) p *= rowbuf[(int64_t)rr[l]*D + j]; s += p; } \
                loc[i] += s;                                                     \
            }                                                                    \
        }                                                                        \
        _Pragma("omp critical")                                                  \
        { for (int32_t i = 0; i < n_tasks; i++) out[i] += loc[i]; }             \
        free(loc); fesetround(_rnd);                                            \
    }                                                                            \
}
GEN_ALPHA_MAC(u16, uint16_t)
GEN_ALPHA_MAC(u32, uint32_t)
#undef GEN_ALPHA_MAC

/* Persistent per-thread f64 scratch: avoids a per-call malloc(>=128KB), which
 * glibc services via mmap+munmap (syscall + page faults on every densify chunk,
 * ~0.1ms/call across 24 threads). Thread-local so each OMP worker keeps its own;
 * grows monotonically and is reused across calls. */
static __thread double *g_scratch = NULL;
static __thread size_t g_scratch_cap = 0;   /* in doubles */
static inline double *fastip_scratch(size_t need_doubles)
{
    if (g_scratch_cap < need_doubles) {
        free(g_scratch);
        g_scratch = (double *)malloc(need_doubles * sizeof(double));
        g_scratch_cap = g_scratch ? need_doubles : 0;
    }
    return g_scratch;
}

/* Multi-accumulator + convert-once dense-alpha (D-slice parallel). Combines the
 * two independent wins: (1) convert each of the n_rows distinct base rows
 * uint->f64 into per-thread scratch ONCE per chunk (5 vpmovzxwd/col instead of
 * ~55 -> relieves the port-5 widening bottleneck that limits mac at 24 threads),
 * and (2) FOUR accumulators to hide the vaddpd reduction latency. The task loop
 * then reads plain f64 (pure load+mul+add). Sound (FE_UPWARD, round-up). */
#define GEN_ALPHA_MC1(SUF, T)                                                    \
void kway_alpha_dslice_mc1_##SUF(                                                \
        const T *__restrict rowbuf, int64_t D, int32_t n_rows,                   \
        const int32_t *__restrict trows, const int32_t *__restrict tk,           \
        int32_t n_tasks, int32_t kmax, double *__restrict out)                  \
{                                                                                \
    for (int32_t i = 0; i < n_tasks; i++) out[i] = 0.0;                         \
    const int64_t CH = 8192;                                                     \
    _Pragma("omp parallel")                                                      \
    {                                                                            \
        int _rnd = fegetround(); fesetround(FE_UPWARD);                          \
        double *sc = fastip_scratch((size_t)n_rows * CH + (size_t)n_tasks);      \
        double *loc = sc + (size_t)n_rows * CH;   /* tail slice = accumulators */ \
        for (int32_t i = 0; i < n_tasks; i++) loc[i] = 0.0;                     \
        _Pragma("omp for schedule(dynamic, 1) nowait")                          \
        for (int64_t c = 0; c < D; c += CH) {                                    \
            int64_t end = (c + CH < D) ? c + CH : D, len = end - c;             \
            for (int32_t r = 0; r < n_rows; r++) {  /* convert base rows once */ \
                const T *src = rowbuf + (int64_t)r * D + c;                      \
                double *d = sc + (int64_t)r * CH;                                \
                int64_t j = 0;                                                   \
                for (; j + 4 <= len; j += 4)                                     \
                    _mm256_storeu_pd(d + j, load_##SUF##x4_as_pd(src + j));      \
                for (; j < len; j++) d[j] = (double)src[j];                      \
            }                                                                    \
            for (int32_t i = 0; i < n_tasks; i++) {                             \
                int k = tk[i];                                                   \
                const int32_t *rr = trows + (int64_t)i * kmax;                   \
                const double *r0 = sc + (int64_t)rr[0] * CH;                     \
                __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(),      \
                        a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();      \
                int64_t j = 0;                                                   \
                for (; j + 16 <= len; j += 16) {                                 \
                    __m256d p0 = _mm256_loadu_pd(r0 + j),                        \
                            p1 = _mm256_loadu_pd(r0 + j + 4),                    \
                            p2 = _mm256_loadu_pd(r0 + j + 8),                    \
                            p3 = _mm256_loadu_pd(r0 + j + 12);                   \
                    for (int l = 1; l < k; l++) {                               \
                        const double *rl = sc + (int64_t)rr[l] * CH + j;         \
                        p0 = _mm256_mul_pd(p0, _mm256_loadu_pd(rl));             \
                        p1 = _mm256_mul_pd(p1, _mm256_loadu_pd(rl + 4));         \
                        p2 = _mm256_mul_pd(p2, _mm256_loadu_pd(rl + 8));         \
                        p3 = _mm256_mul_pd(p3, _mm256_loadu_pd(rl + 12));        \
                    }                                                           \
                    a0 = _mm256_add_pd(a0, p0); a1 = _mm256_add_pd(a1, p1);      \
                    a2 = _mm256_add_pd(a2, p2); a3 = _mm256_add_pd(a3, p3);      \
                }                                                               \
                a0 = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)); \
                double s = hsum256(a0);                                          \
                for (; j + 4 <= len; j += 4) {                                   \
                    __m256d p = _mm256_loadu_pd(r0 + j);                         \
                    for (int l = 1; l < k; l++)                                  \
                        p = _mm256_mul_pd(p, _mm256_loadu_pd(sc + (int64_t)rr[l]*CH + j)); \
                    s += hsum256(p);                                             \
                }                                                               \
                for (; j < len; j++) { double p = r0[j];                        \
                    for (int l = 1; l < k; l++) p *= sc[(int64_t)rr[l]*CH + j]; s += p; } \
                loc[i] += s;                                                     \
            }                                                                    \
        }                                                                        \
        _Pragma("omp critical")                                                  \
        { for (int32_t i = 0; i < n_tasks; i++) out[i] += loc[i]; }             \
        fesetround(_rnd);                                                       \
    }                                                                            \
}
GEN_ALPHA_MC1(u16, uint16_t)
GEN_ALPHA_MC1(u32, uint32_t)
#undef GEN_ALPHA_MC1

/* Convert-once dense-alpha (D-slice parallel). Same per-task register-blocked
 * product+reduce as kway_alpha_dslice_*, but each of the n_rows distinct base
 * rows is converted uint->f64 into a per-thread scratch ONCE per column chunk
 * (n_rows converts/col) instead of once per (task,member) pair (~55/col). The
 * task loop then reads plain f64 (no vpmovzx/vcvtdq2pd) -> relieves port-5, the
 * measured bottleneck. Reduction stays in registers (no product scratch). */
#define GEN_ALPHA_C1(SUF, T)                                                     \
void kway_alpha_dslice_c1_##SUF(                                                 \
        const T *__restrict rowbuf, int64_t D, int32_t n_rows,                   \
        const int32_t *__restrict trows, const int32_t *__restrict tk,           \
        int32_t n_tasks, int32_t kmax, double *__restrict out)                  \
{                                                                                \
    for (int32_t i = 0; i < n_tasks; i++) out[i] = 0.0;                         \
    const int64_t CH = 8192;                                                     \
    _Pragma("omp parallel")                                                      \
    {                                                                            \
        int _rnd = fegetround(); fesetround(FE_UPWARD);                          \
        double *sc = (double *)malloc((size_t)n_rows * CH * sizeof(double));     \
        double *loc = (double *)calloc((size_t)n_tasks, sizeof(double));         \
        _Pragma("omp for schedule(dynamic, 1) nowait")                          \
        for (int64_t c = 0; c < D; c += CH) {                                    \
            int64_t end = (c + CH < D) ? c + CH : D, len = end - c;             \
            for (int32_t r = 0; r < n_rows; r++) {  /* convert base rows once */ \
                const T *src = rowbuf + (int64_t)r * D + c;                      \
                double *d = sc + (int64_t)r * CH;                                \
                int64_t j = 0;                                                   \
                for (; j + 4 <= len; j += 4)                                     \
                    _mm256_storeu_pd(d + j, load_##SUF##x4_as_pd(src + j));      \
                for (; j < len; j++) d[j] = (double)src[j];                      \
            }                                                                    \
            for (int32_t i = 0; i < n_tasks; i++) {                             \
                int k = tk[i];                                                   \
                const int32_t *rr = trows + (int64_t)i * kmax;                   \
                const double *r0 = sc + (int64_t)rr[0] * CH;                     \
                __m256d acc = _mm256_setzero_pd(); int64_t j = 0;              \
                for (; j + 4 <= len; j += 4) {                                   \
                    __m256d p = _mm256_loadu_pd(r0 + j);                        \
                    for (int l = 1; l < k; l++)                                 \
                        p = _mm256_mul_pd(p, _mm256_loadu_pd(sc + (int64_t)rr[l] * CH + j)); \
                    acc = _mm256_add_pd(acc, p);                               \
                }                                                               \
                double s = hsum256(acc);                                        \
                for (; j < len; j++) { double p = r0[j];                        \
                    for (int l = 1; l < k; l++) p *= sc[(int64_t)rr[l]*CH + j]; s += p; } \
                loc[i] += s;                                                     \
            }                                                                    \
        }                                                                        \
        _Pragma("omp critical")                                                  \
        { for (int32_t i = 0; i < n_tasks; i++) out[i] += loc[i]; }             \
        free(sc); free(loc); fesetround(_rnd);                                   \
    }                                                                            \
}
GEN_ALPHA_C1(u16, uint16_t)
GEN_ALPHA_C1(u32, uint32_t)
#undef GEN_ALPHA_C1

/* FUSED densify+alpha (D-slice parallel, column chunk `chunk`; <= 0 means 8192).
 * Eliminates the separate materialize pass AND its cross-core cache traffic:
 * each thread, for the column chunk it
 * owns, densifies the n_rows distinct base rows STRAIGHT FROM THE GLOBAL CSR into
 * its own f64 scratch (per-chunk lower_bound + forward scatter, col sorted), then
 * computes the tasks reading that scratch. Same thread writes and reads the dense
 * values -> no shared arena, no materialize->alpha handoff. Reads u32 CSR counts
 * and widens to f64 (exact; counts < 2^32), so no uint16/uint32 arena split.
 * FE_UPWARD on every product/sum -> sound upper bound. */
#define GEN_ALPHA_FUSED(VNAME, BODY)                                             \
void kway_alpha_fused_##VNAME(                                                   \
        const uint32_t *__restrict sp_data, const uint32_t *__restrict sp_col,   \
        const int64_t *__restrict sp_indptr, const int64_t *__restrict row_ids,  \
        int32_t n_rows, int64_t D,                                               \
        const int32_t *__restrict trows, const int32_t *__restrict tk,           \
        int32_t n_tasks, int32_t kmax,                                           \
        const int32_t *__restrict ops, int32_t n_ops,                            \
        const int32_t *__restrict task_slot, int32_t n_slots,                    \
        int64_t chunk, double *__restrict out)                                  \
{                                                                                \
    for (int32_t i = 0; i < n_tasks; i++) out[i] = 0.0;                         \
    const int64_t CH = chunk > 0 ? chunk : 8192;                                \
    int32_t nsc = (n_slots > n_rows) ? n_slots : n_rows;                        \
    _Pragma("omp parallel")                                                      \
    {                                                                            \
        int _rnd = fegetround(); fesetround(FE_UPWARD);                          \
        double *sc = fastip_scratch((size_t)nsc * CH + (size_t)n_tasks);         \
        double *loc = sc + (size_t)nsc * CH;                                     \
        for (int32_t i = 0; i < n_tasks; i++) loc[i] = 0.0;                     \
        _Pragma("omp for schedule(dynamic, 1) nowait")                          \
        for (int64_t c = 0; c < D; c += CH) {                                    \
            int64_t end = (c + CH < D) ? c + CH : D, len = end - c;             \
            for (int32_t r = 0; r < n_rows; r++) {  /* densify from CSR -> f64 */ \
                double *d = sc + (int64_t)r * CH;                                \
                memset(d, 0, (size_t)len * sizeof(double));                      \
                int64_t s = sp_indptr[row_ids[r]], e = sp_indptr[row_ids[r]+1];  \
                int64_t lo = s, hi = e;                                          \
                while (lo < hi) { int64_t m = (lo + hi) >> 1;                    \
                    if ((int64_t)sp_col[m] < c) lo = m + 1; else hi = m; }      \
                for (int64_t t = lo; t < e && (int64_t)sp_col[t] < end; t++)    \
                    d[sp_col[t] - c] = (double)sp_data[t];                       \
            }                                                                    \
            BODY                                                                 \
        }                                                                        \
        _Pragma("omp critical")                                                  \
        { for (int32_t i = 0; i < n_tasks; i++) out[i] += loc[i]; }             \
        fesetround(_rnd);                                                       \
    }                                                                            \
}

/* per-task multi-accumulator (4-way, 16-wide) compute over the f64 scratch */
#define FUSED_BODY_TASK                                                          \
    (void)ops; (void)n_ops; (void)task_slot; (void)n_slots;                     \
    for (int32_t i = 0; i < n_tasks; i++) {                                      \
        int k = tk[i]; const int32_t *rr = trows + (int64_t)i * kmax;           \
        const double *r0 = sc + (int64_t)rr[0] * CH;                            \
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(),             \
                a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();             \
        int64_t j = 0;                                                          \
        for (; j + 16 <= len; j += 16) {                                        \
            __m256d p0 = _mm256_loadu_pd(r0 + j), p1 = _mm256_loadu_pd(r0+j+4), \
                    p2 = _mm256_loadu_pd(r0+j+8), p3 = _mm256_loadu_pd(r0+j+12); \
            for (int l = 1; l < k; l++) {                                       \
                const double *rl = sc + (int64_t)rr[l] * CH + j;                \
                p0 = _mm256_mul_pd(p0, _mm256_loadu_pd(rl));                    \
                p1 = _mm256_mul_pd(p1, _mm256_loadu_pd(rl + 4));                \
                p2 = _mm256_mul_pd(p2, _mm256_loadu_pd(rl + 8));                \
                p3 = _mm256_mul_pd(p3, _mm256_loadu_pd(rl + 12));              \
            }                                                                   \
            a0 = _mm256_add_pd(a0, p0); a1 = _mm256_add_pd(a1, p1);             \
            a2 = _mm256_add_pd(a2, p2); a3 = _mm256_add_pd(a3, p3);             \
        }                                                                       \
        a0 = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));       \
        double ss = hsum256(a0);                                                \
        for (; j + 4 <= len; j += 4) {                                          \
            __m256d p = _mm256_loadu_pd(r0 + j);                                \
            for (int l = 1; l < k; l++)                                         \
                p = _mm256_mul_pd(p, _mm256_loadu_pd(sc + (int64_t)rr[l]*CH + j)); \
            ss += hsum256(p);                                                   \
        }                                                                       \
        for (; j < len; j++) { double p = r0[j];                               \
            for (int l = 1; l < k; l++) p *= sc[(int64_t)rr[l]*CH + j]; ss += p; } \
        loc[i] += ss;                                                            \
    }

/* subset-DP compute over the f64 scratch (base rows already in slots 0..n_rows-1) */
#define FUSED_BODY_DP                                                            \
    (void)trows; (void)tk; (void)kmax;                                          \
    for (int32_t o = 0; o < n_ops; o++) {                                       \
        const int32_t *op = ops + (int64_t)o * 3;                              \
        double *d = sc + (int64_t)op[0] * CH;                                   \
        const double *a = sc + (int64_t)op[1] * CH, *b = sc + (int64_t)op[2]*CH; \
        int64_t j = 0;                                                          \
        for (; j + 4 <= len; j += 4)                                            \
            _mm256_storeu_pd(d + j, _mm256_mul_pd(                              \
                _mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j)));               \
        for (; j < len; j++) d[j] = a[j] * b[j];                               \
    }                                                                           \
    for (int32_t i = 0; i < n_tasks; i++) {                                     \
        const double *p = sc + (int64_t)task_slot[i] * CH;                     \
        __m256d acc = _mm256_setzero_pd(); int64_t j = 0;                      \
        for (; j + 4 <= len; j += 4)                                            \
            acc = _mm256_add_pd(acc, _mm256_loadu_pd(p + j));                  \
        double ss = hsum256(acc); for (; j < len; j++) ss += p[j];            \
        loc[i] += ss;                                                           \
    }

GEN_ALPHA_FUSED(task, FUSED_BODY_TASK)
GEN_ALPHA_FUSED(dp, FUSED_BODY_DP)
#undef GEN_ALPHA_FUSED

/* Subset-sharing DP dense-alpha (D-slice parallel). The k>=3 IPs of one query
 * are all k-subsets of ONE pool's few dense rows, so a per-task product re-loads
 * and re-CONVERTS the same base rows ~55 times/col over only ~5 distinct rows and
 * recomputes shared sub-products. This kernel instead, per column chunk:
 *   1. converts each of the n_rows distinct base rows to f64 scratch ONCE
 *      (n_rows converts/col, not one per (task,member) pair);
 *   2. executes a precomputed product DAG (`ops`: dst = src1 * src2, topological)
 *      that builds every requested subset product from a shared prefix * one base
 *      row -> ~22 mults/col instead of ~39, and NO redundant converts;
 *   3. reduces each task's leaf product slot into a per-thread partial sum.
 * Parallel over COLUMN chunks so a ~16-IP batch saturates all cores. Every op
 * runs under FE_UPWARD (counts >= 0), so each product/sum rounds up -> the result
 * is a sound upper bound >= the exact integer IP (bit-identical below 2^53). */
#define GEN_ALPHA_DP(SUF, T)                                                     \
void kway_alpha_dslice_dp_##SUF(                                                 \
        const T *__restrict rowbuf, int64_t D, int32_t n_rows,                   \
        const int32_t *__restrict ops, int32_t n_ops,                            \
        const int32_t *__restrict task_slot, int32_t n_tasks,                    \
        int32_t n_slots, double *__restrict out)                                \
{                                                                                \
    for (int32_t i = 0; i < n_tasks; i++) out[i] = 0.0;                         \
    const int64_t CH = 4096;                                                     \
    _Pragma("omp parallel")                                                      \
    {                                                                            \
        int _rnd = fegetround(); fesetround(FE_UPWARD);                          \
        double *sc = (double *)malloc((size_t)n_slots * CH * sizeof(double));    \
        double *loc = (double *)calloc((size_t)n_tasks, sizeof(double));         \
        _Pragma("omp for schedule(dynamic, 1) nowait")                          \
        for (int64_t c = 0; c < D; c += CH) {                                    \
            int64_t end = (c + CH < D) ? c + CH : D, len = end - c;             \
            for (int32_t r = 0; r < n_rows; r++) {  /* convert base rows once */ \
                const T *src = rowbuf + (int64_t)r * D + c;                      \
                double *d = sc + (int64_t)r * CH;                                \
                int64_t j = 0;                                                   \
                for (; j + 4 <= len; j += 4)                                     \
                    _mm256_storeu_pd(d + j, load_##SUF##x4_as_pd(src + j));      \
                for (; j < len; j++) d[j] = (double)src[j];                      \
            }                                                                    \
            for (int32_t o = 0; o < n_ops; o++) {   /* build subset products */  \
                const int32_t *op = ops + (int64_t)o * 3;                        \
                double *d = sc + (int64_t)op[0] * CH;                            \
                const double *a = sc + (int64_t)op[1] * CH;                      \
                const double *b = sc + (int64_t)op[2] * CH;                      \
                int64_t j = 0;                                                   \
                for (; j + 4 <= len; j += 4)                                     \
                    _mm256_storeu_pd(d + j, _mm256_mul_pd(                       \
                        _mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j)));        \
                for (; j < len; j++) d[j] = a[j] * b[j];                        \
            }                                                                    \
            for (int32_t i = 0; i < n_tasks; i++) {  /* reduce leaf products */  \
                const double *p = sc + (int64_t)task_slot[i] * CH;              \
                __m256d acc = _mm256_setzero_pd(); int64_t j = 0;               \
                for (; j + 4 <= len; j += 4)                                     \
                    acc = _mm256_add_pd(acc, _mm256_loadu_pd(p + j));           \
                double s = hsum256(acc); for (; j < len; j++) s += p[j];        \
                loc[i] += s;                                                     \
            }                                                                    \
        }                                                                        \
        _Pragma("omp critical")                                                  \
        { for (int32_t i = 0; i < n_tasks; i++) out[i] += loc[i]; }             \
        free(sc); free(loc); fesetround(_rnd);                                   \
    }                                                                            \
}
GEN_ALPHA_DP(u16, uint16_t)
GEN_ALPHA_DP(u32, uint32_t)
#undef GEN_ALPHA_DP

/* Densify the given global-CSR rows into a compact dense uint32 arena (n_rows*D,
 * row r at dense_out + r*D), once per query. Parallel over rows; each row is a
 * memset + a near-sequential (col-sorted) scatter. */
void materialize_dense_rows_u32(const uint32_t *__restrict sp_data,
                                const uint32_t *__restrict sp_col,
                                const int64_t *__restrict sp_indptr,
                                const int64_t *__restrict row_ids,
                                int32_t n_rows, int64_t D,
                                uint32_t *__restrict dense_out)
{
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t r = 0; r < n_rows; r++) {
        uint32_t *dst = dense_out + (int64_t)r * D;
        memset(dst, 0, (size_t)D * sizeof(uint32_t));
        int64_t s = sp_indptr[row_ids[r]], e = sp_indptr[row_ids[r] + 1];
        for (int64_t t = s; t < e; t++) dst[sp_col[t]] = sp_data[t];
    }
}

/* Dense-alpha over a uint32 arena (the bandwidth-optimal variant). Round-up. */
void kway_alpha_batch_u32(const uint32_t *__restrict rowbuf, int64_t D,
                          const int32_t *__restrict trows, const int32_t *__restrict tk,
                          int32_t n_tasks, int32_t kmax, double *__restrict out)
{
    #pragma omp parallel
    {
        int _rnd = fegetround();
        fesetround(FE_UPWARD);
        #pragma omp for schedule(dynamic, 1)
        for (int32_t i = 0; i < n_tasks; i++) {
            int k = tk[i];
            const int32_t *rr = trows + (int64_t)i * kmax;
            const uint32_t *r0 = rowbuf + (int64_t)rr[0] * D;
            __m256d acc = _mm256_setzero_pd();
            int64_t j = 0;
            for (; j + 4 <= D; j += 4) {
                __m256d p = load_u32x4_as_pd(r0 + j);
                for (int l = 1; l < k; l++)
                    p = _mm256_mul_pd(p, load_u32x4_as_pd(rowbuf + (int64_t)rr[l] * D + j));
                acc = _mm256_add_pd(acc, p);
            }
            double s = hsum256(acc);
            for (; j < D; j++) {
                double p = r0[j];
                for (int l = 1; l < k; l++) p *= rowbuf[(int64_t)rr[l] * D + j];
                s += p;
            }
            out[i] = s;
        }
        fesetround(_rnd);
    }
}

void kway_alpha_batch(const double *__restrict rowbuf, int64_t D,
                      const int32_t *__restrict trows, const int32_t *__restrict tk,
                      int32_t n_tasks, int32_t kmax, double *__restrict out)
{
    #pragma omp parallel
    {
        int _rnd = fegetround();
        fesetround(FE_UPWARD);
        #pragma omp for schedule(dynamic, 4)
        for (int32_t i = 0; i < n_tasks; i++) {
            int k = tk[i];
            const int32_t *rr = trows + (int64_t)i * kmax;
            const double *r0 = rowbuf + (int64_t)rr[0] * D;
            __m256d acc = _mm256_setzero_pd();
            int64_t j = 0;
            for (; j + 4 <= D; j += 4) {
                __m256d p = _mm256_loadu_pd(r0 + j);
                for (int l = 1; l < k; l++)
                    p = _mm256_mul_pd(p, _mm256_loadu_pd(rowbuf + (int64_t)rr[l] * D + j));
                acc = _mm256_add_pd(acc, p);
            }
            double s = hsum256(acc);
            for (; j < D; j++) {
                double p = r0[j];
                for (int l = 1; l < k; l++) p *= rowbuf[(int64_t)rr[l] * D + j];
                s += p;
            }
            out[i] = s;
        }
        fesetround(_rnd);
    }
}
