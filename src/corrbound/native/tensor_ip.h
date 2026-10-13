/* tensor_ip.h -- ALL-C tensor inner-product path.
 *
 * Loads the tensor.bin blob (tensor_blob.py contract) and, entirely in C:
 *   - resolves each (rel, jv, candidate predicate) to its degree-vector row
 *     (get_cached_index) for BOTH the k-way global CSR and the 2-way SVD pickle;
 *   - enumerates connected 2/3/4/5-relation subqueries over the join pools and, per
 *     subquery, the cross product of the members' candidate rows;
 *   - computes the 2-way SVD dots and the k>=3 IPs (reusing ckernel.c: fused dense
 *     alpha + leader-probe sparse, FE_UPWARD sound) + the supplement, one batch each;
 *   - assembles the DotProdStats list: per subquery the MIN over its candidate
 *     combinations (every combination is an upper bound).
 *
 * The k>=3 kernels round toward +infinity (sound cardinality upper bound; exact
 * below 2^53). The 2-way dots are a float64 reduction of the float32 embeddings
 * (matches the production einsum to <= 1e-6 relative).
 */
#ifndef TENSOR_IP_H
#define TENSOR_IP_H

#ifdef __cplusplus
extern "C" {
#endif

void *tensor_ip_load(const char *blob_path);   /* mmap the blob; NULL on failure */
void  tensor_ip_free(void *h);
int   tensor_ip_set_threads(int n);            /* cap OpenMP threads; returns effective */

/* ---- staged/standalone entries (parity checks) ---- */

/* k>=3 batch over global CSR rows. task_grows is n_tasks*5 int64 GLOBAL rows
 * (padded); out[i] = IP_{task_k[i]} (+ supplement). Sound upper bound. */
void tensor_ip_kway(void *h, int n_tasks, const int *task_k,
                    const long *task_grows, double *out);

/* 2-way batch. For pair i: dot(X_hat[jvc2[i]][rowA[i]], X_hat[jvc2[i]][rowB[i]])
 * over the 2-way embedding of jvc2[i] (== a1's jvc, as in the Python 2-way dots). */
void tensor_ip_twoway(void *h, int n_pairs, const int *jvc2,
                      const int *rowA, const int *rowB, double *out);
/* same, with a separate join-var-class embedding per side */
void tensor_ip_twoway2(void *h, int n_pairs, const int *jvcA, const int *rowA,
                       const int *jvcB, const int *rowB, double *out);

/* Resolve one member. Returns 1 if tensor-covered (found), 0 otherwise; on hit
 * fills *gid, *kway_grow (global CSR row), *jvc2, *tworow. pred_kind: 0 = no
 * predicate (unconstrained), 1 = MCV, 2 = RANGE. dvar/bucket used iff kind != 0. */
int tensor_ip_resolve(void *h, const char *rel, const char *jv,
                      int pred_kind, const char *dvar, long bucket,
                      int *gid, long *kway_grow, int *jvc2, int *tworow);

/* Full path with candidate lists (CorrBound tensor variant "all": one candidate per predicate
 * of the member's relation -- MCV row for an equality, histogram-bucket row for a range, the
 * unconstrained row if the value has none -- plus the unconstrained row; the result of a
 * subquery is the MIN over the cross product of its members' candidates).
 *   mem_pool / mem_rel / mem_jv : as in tensor_ip_full below
 *   mem_ncand[i]                : number of candidates of member i (>= 1)
 *   cand_kind / cand_dv / cand_bucket : the candidates of all members, concatenated in member
 *                                 order (member i owns sum(mem_ncand[:i]) .. + mem_ncand[i]-1);
 *                                 kind 0 unconstrained / 1 MCV / 2 RANGE as in tensor_ip_full
 * Candidates that resolve to the same rows are merged. A candidate whose data_var or row is
 * missing is an error only if a product uses it.
 * n_ips (may be NULL) <- [2-way dots computed, k>=3 IPs computed, candidates after merging].
 * Output and return code as in tensor_ip_full. */
int tensor_ip_full_cand(void *h, int n_members,
                        const int *mem_pool, const char **mem_rel, const char **mem_jv,
                        const int *mem_ncand, const int *cand_kind, const char **cand_dv,
                        const long *cand_bucket,
                        int out_cap, int *out_pool, int *out_k, int *out_mem,
                        double *out_est, int *n_out, long *n_ips);

/* Full path, ONE candidate per member (== tensor_ip_full_cand with mem_ncand = 1).
 *
 * Members (i = 0..n_members-1) describe every (alias, join_col) pool entry:
 *   mem_pool[i]      : join_pool_id
 *   mem_rel[i]       : relation name (LOWERCASE), NUL-terminated (own storage)
 *   mem_jv[i]        : join column (LOWERCASE)
 *   mem_kind[i]      : 0 unconstrained / 1 MCV / 2 RANGE  (e.g. the most selective predicate)
 *   mem_dv[i]        : predicate column (LOWERCASE) if kind != 0 (else ignored)
 *   mem_bucket[i]    : mcv_id (kind 1) or range_id (kind 2), else ignored
 * (rel/jv/dv are arrays of `const char *`.)
 *
 * Output (n_out entries, capacity out_cap):
 *   out_pool[e], out_k[e], out_est[e]
 *   out_mem[e*5 + l] = the member index at position l (l < k), else -1.
 * Returns 0 on success, negative on error (out_cap overflow / missing map entry). */
int tensor_ip_full(void *h, int n_members,
                   const int *mem_pool, const char **mem_rel, const char **mem_jv,
                   const int *mem_kind, const char **mem_dv, const long *mem_bucket,
                   int out_cap, int *out_pool, int *out_k, int *out_mem,
                   double *out_est, int *n_out);

const char *tensor_ip_error(void *h);

#ifdef __cplusplus
}
#endif
#endif
