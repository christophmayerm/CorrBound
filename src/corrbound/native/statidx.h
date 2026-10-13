/* statidx.h -- native (C) reader for the stat_index.bin blob.
 * Mirrors src/corrbound/native/stat_index.py (the reference implementation) bit-for-bit.
 * All functions are plain C, callable from Python via ctypes. */
#ifndef STATIDX_H
#define STATIDX_H

#ifdef __cplusplus
extern "C" {
#endif

void  *statidx_load(const char *path);
void   statidx_free(void *h);

/* MCV lookup: value present -> its mcv_id, absent -> -1. */
long   statidx_mcv_id_int(void *h, const char *rel, const char *col, long value);
long   statidx_mcv_id_str(void *h, const char *rel, const char *col, const char *value);

/* First histogram bucket (min bucket_id) covering [left,right]; -1 if none. */
long   statidx_range_id(void *h, const char *rel, const char *col,
                        int has_left, long left, int has_right, long right);

/* Most-selective: own-predicate condition set -> rows sorted by (l1, row_idx).
 * conditions: agg_code[n] (1=MCV,2=RANGE,3=NONMCV), pred_col[n], pvid[n]
 *             (pvid = -1 for NONMCV / none).
 * fills out_agg/out_pred_col_sid/out_pvid (capacity cap); returns count,
 * or -1 if cap too small. out_pvid = -1 encodes a null bucket. */
int    statidx_most_selective(void *h, const char *rel, const char *jv,
                              int n, const int *agg_code, const char **pred_col,
                              const long *pvid,
                              int cap, int *out_agg, int *out_pred_col_sid,
                              long *out_pvid);

/* Predicate MIN-agg over own+pkfk condition set -> 12 doubles (NaN=SQL NULL).
 * returns 1 if any row matched, 0 if none (all-NaN), -1 if no conditions. */
int    statidx_predicate_norms(void *h, const char *rel, const char *jv, int p_max,
                               int n_own, const int *own_agg, const char **own_col,
                               const long *own_pvid,
                               int n_pk, const char **pk_rel, const char **pk_fk,
                               const char **pk_pk, const int *pk_agg,
                               const char **pk_col, const long *pk_pvid,
                               double *out12);

/* NOPRED row with max pred_value_id -> 12 transformed doubles; 1/0. */
int    statidx_base_full(void *h, const char *rel, const char *jv, int p_max,
                         double *out12);

/* NOPRED row: min pred_value_id (>= prefix if prefix != -1) -> 12 doubles; 1/0. */
int    statidx_base_safe(void *h, const char *rel, const char *jv, long prefix,
                         int p_max, double *out12);

/* sid -> null-terminated string (for decoding out_pred_col_sid). */
const char *statidx_sid_str(void *h, int sid);

#ifdef __cplusplus
}
#endif
#endif
