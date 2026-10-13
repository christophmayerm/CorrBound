/* cparse.h -- native (C) SQL parser for the restricted CorrBound grammar
 *
 * Reproduces the Python sqlparse-based parser (checked by parity_check.py). Loads the schema (relations/columns/types + fk_pk_joins) from
 * the v2 stat_index.bin blob so it is self-contained. Produces the full parsed
 * structure (vertices, equalities, MERGED inequalities, join columns, pk_fk_info,
 * and the join_pool_map) exposed to Python via ctypes accessors.
 *
 * value kind: 0 = int (long), 1 = str (utf-8), 2 = float/date (double epoch).
 */
#ifndef CPARSE_H
#define CPARSE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Load schema from the v2 blob; reusable across many parses. NULL on failure. */
void       *cparse_load(const char *blob_path);
void        cparse_free(void *ctx);
const char *cparse_error(void *ctx);          /* last error message */

/* Parse one SQL string. Opaque parse handle, or NULL on error (see cparse_error). */
void       *cparse_parse(void *ctx, const char *sql);
void        cparse_free_parse(void *p);

/* ---- vertices ---- */
int         cparse_num_vertices(void *p);
const char *cparse_vertex_alias(void *p, int vi);
const char *cparse_vertex_relation(void *p, int vi);
int         cparse_vertex_relation_id(void *p, int vi);

/* ---- equalities (col OP value); kind 0=int 1=str 2=float ---- */
int         cparse_num_equalities(void *p, int vi);
const char *cparse_eq_col(void *p, int vi, int ei);
int         cparse_eq_kind(void *p, int vi, int ei);
long        cparse_eq_ival(void *p, int vi, int ei);
double      cparse_eq_dval(void *p, int vi, int ei);
const char *cparse_eq_sval(void *p, int vi, int ei);
const char *cparse_eq_type(void *p, int vi, int ei);   /* value_type: int/str/date */

/* ---- inequalities (ALREADY MERGED per column) ---- */
int         cparse_num_inequalities(void *p, int vi);
const char *cparse_ineq_col(void *p, int vi, int ii);
int         cparse_ineq_kind(void *p, int vi, int ii);
const char *cparse_ineq_type(void *p, int vi, int ii);
int         cparse_ineq_has_left(void *p, int vi, int ii);
long        cparse_ineq_left_ival(void *p, int vi, int ii);
double      cparse_ineq_left_dval(void *p, int vi, int ii);
const char *cparse_ineq_left_sval(void *p, int vi, int ii);
int         cparse_ineq_left_incl(void *p, int vi, int ii);
int         cparse_ineq_has_right(void *p, int vi, int ii);
long        cparse_ineq_right_ival(void *p, int vi, int ii);
double      cparse_ineq_right_dval(void *p, int vi, int ii);
const char *cparse_ineq_right_sval(void *p, int vi, int ii);
int         cparse_ineq_right_incl(void *p, int vi, int ii);

/* ---- join columns per vertex ---- */
int         cparse_num_join_cols(void *p, int vi);
const char *cparse_join_col(void *p, int vi, int ji);

/* ---- pk_fk_info per vertex: (pk_alias, fk, pk) ---- */
int         cparse_num_pkfk(void *p, int vi);
const char *cparse_pkfk_pkalias(void *p, int vi, int ki);
const char *cparse_pkfk_fk(void *p, int vi, int ki);
const char *cparse_pkfk_pk(void *p, int vi, int ki);

/* ---- join_pool_map: entry i = (alias, col) -> pool_id ---- */
int         cparse_num_pool_entries(void *p);
const char *cparse_pool_alias(void *p, int i);
const char *cparse_pool_col(void *p, int i);
int         cparse_pool_id(void *p, int i);

#ifdef __cplusplus
}
#endif
#endif
