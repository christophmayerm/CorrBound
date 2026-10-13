/* native.h -- native stat/idx fetch over an already-parsed query.
 *
 * Reproduces CorrBound's shipped Python fetcher
 *   corrbound.acyclic.stat_fetcher.main._fetch_statistics
 * (DuckDB queries against the `norms`, `*_mcv`, `*_histogram` tables) on top of the
 * mmap'd stat_index.bin blob (statidx.c) and a cparse.c parse handle.
 *
 * Outputs are written into caller-provided buffers described by nf_out_t. Strings
 * (aliases / columns) are appended to `names` as NUL-terminated utf-8 and referenced
 * by byte offset.
 */
#ifndef NATIVE_H
#define NATIVE_H

#ifdef __cplusplus
extern "C" {
#endif

#define NF_N_RAW 12   /* l0, l1, l2..l10, l_inf  (p_max = 10) */

typedef struct {
    /* capacities (set by the caller) */
    int stat_cap, idx_cap, msp_cap, names_cap;

    /* STATISTICS dict: n_stat entries, st_norm[i*12 + c]; NaN encodes Python None */
    double *st_norm; int *st_alias_off; int *st_col_off; int n_stat;

    /* predicate ids, one entry per parsed equality (kind 0, val = mcv_id) and per
     * MERGED inequality (kind 1, val = range_id); val = -1 encodes None */
    int *ix_kind; int *ix_alias_off; int *ix_col_off; long *ix_val; int n_idx;

    /* most-selective predicate per (alias, join col) that got an entry (msp_cap = 0: not computed):
     * kind 0 none / 1 MCV / 2 RANGE, col = predicate column (-1 if kind 0),
     * val = mcv_id / range_id (-1 if kind 0) */
    int *msp_alias_off, *msp_jc_off, *msp_kind, *msp_col_off; long *msp_val; int n_msp;

    char *names; int names_len;
    char err[256];
} nf_out_t;

/* Fetch statistics + ids for the parse handle `parse` (from cparse_parse) using
 * the statidx handle `stat` (from statidx_load). Returns 0 on success, negative on
 * error (see o->err). Errors mirror the cases where the Python path would raise
 * (e.g. a NULL l0 entering int(), a missing NOPRED row). */
int native_fetch_parsed(void *stat, void *parse, int p_max, nf_out_t *o);

#ifdef __cplusplus
}
#endif
#endif
