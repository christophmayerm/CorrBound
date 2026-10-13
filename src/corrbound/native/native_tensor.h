/* native_tensor.h -- ONE C call: SQL parse + norms/idx fetch + tensor dot stats.
 *
 * nt_fetch parses the
 * SQL once (cparse.c), fetches the l_p-norm statistics + predicate ids exactly like
 * CorrBound's Python fetcher (native.c over statidx.c), and computes the CorrBound
 * DotProdStats (2-way SVD dots + 3/4/5-way generalized inner products, tensor_ip.c
 * over ckernel.c), timing each of the three phases with CLOCK_MONOTONIC.
 */
#ifndef NATIVE_TENSOR_H
#define NATIVE_TENSOR_H

#ifdef __cplusplus
extern "C" {
#endif

/* tensor_blob may be NULL or "" -> statistics only (no dot stats). NULL on failure. */
void       *nt_load(const char *stat_blob, const char *tensor_blob);
void        nt_free(void *h);
const char *nt_error(void *h);
int         nt_set_threads(int n);       /* OpenMP threads of the k-way kernels */

/* Tensor variant (== corrbound.tensor.tensor CompressedTensor variants):
 *   NT_VARIANT_ALL (default): per (alias, join column) the candidate rows are one per predicate
 *     of the alias (equality -> MCV row, range -> histogram-bucket row, no id -> unconstrained)
 *     plus the unconstrained row; each 2..5-way value is the MIN over all candidate combinations.
 *   NT_VARIANT_MOST_SELECTIVE: one row per (alias, join column), its most selective predicate.
 * nt_set_variant returns the variant in effect (an unknown value leaves it unchanged). */
#define NT_VARIANT_ALL            0
#define NT_VARIANT_MOST_SELECTIVE 1
int         nt_set_variant(void *h, int variant);
/* counts of the last successful nt_fetch: [DotProdStats entries, 2-way dots computed,
 * k>=3 inner products computed, candidate rows after merging duplicates] */
void        nt_last_counts(void *h, long *out4);

/* All strings (aliases / columns) go to `names` (NUL-terminated, byte offsets).
 *
 * STATISTICS : st_norm[i*12+c], st_alias_off[i], st_col_off[i]            (n_stat)
 * IDS        : ix_kind[i] (0 equality->mcv_id, 1 inequality->range_id),
 *              ix_alias_off[i], ix_col_off[i], ix_val[i] (-1 = None)     (n_idx)
 * DOT stats  : dot_pool[e] (native pool id), dot_k[e], dot_est[e],
 *              dot_alias_off[e*5+l], dot_col_off[e*5+l] for l < k, else -1 (n_dot)
 * t_us[3]    : parse, fetch (stats + ids; + most-selective predicates for that variant),
 *              gip (candidate rows + products) microseconds
 *
 * Returns 0 on success, negative on error (nt_error). */
int nt_fetch(void *h, const char *sql, int p_max,
             int stat_cap, double *st_norm, int *st_alias_off, int *st_col_off, int *n_stat,
             int idx_cap, int *ix_kind, int *ix_alias_off, int *ix_col_off, long *ix_val, int *n_idx,
             int dot_cap, int *dot_pool, int *dot_k, int *dot_alias_off, int *dot_col_off,
             double *dot_est, int *n_dot,
             int names_cap, char *names, int *names_len,
             double *t_us);

#ifdef __cplusplus
}
#endif
#endif
