/* native.c -- native stat/idx fetch (see native.h).
 *
 * Reproduces corrbound.acyclic.stat_fetcher.main._fetch_statistics step by step:
 *   1. compute_predicate_ids        : mcv_id per equality, range_id per merged inequality
 *   1.1 compute_predicate_selectivities : most-selective (own MCV/RANGE/NONMCV rows,
 *                                     ORDER BY l1 ASC; first MCV/RANGE row wins)
 *   2. fetch_predicate_norms        : MIN-agg over the own + PK-FK condition OR-set
 *                                     (key present iff the condition list is non-empty;
 *                                     all-NULL row if no norms row matches)
 *   3. compute_join_pool_domain_sizes : per pool min over int(pred l0) of present keys
 *                                     and int(l0) of the NOPRED row with max pred_value_id
 *   4. fetch_base_norms             : NOPRED row with min pred_value_id >= domain size,
 *                                     elementwise Python min(base, pred)
 * All lookups go to the statidx.c resolver; there is no Python in the loop.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cparse.h"
#include "statidx.h"
#include "native.h"

#define N_RAW      NF_N_RAW
#define MAXV       64
#define MAXEQ      64
#define MAXINEQ    64
#define MAXJC      64
#define MAXPKFK    64
#define MAXPOOL    1025
#define MAXCOND    4096      /* own / pkfk condition scratch */
#define MSP_SCR    65536     /* most-selective row scratch */

/* value kinds (must match cparse.c VK_*) */
#define VK_INT 0
#define VK_STR 1
#define VK_FLOAT 2

typedef struct { const char *col; long mcv_id; } req_t;     /* mcv_id = -1 => None */
typedef struct { const char *col; long range_id; } rineq_t; /* range_id = -1 => None */

typedef struct {
    const char *alias;
    const char *rel;
    req_t   eq[MAXEQ];     int n_eq;
    rineq_t ineq[MAXINEQ]; int n_ineq;
    const char *jc[MAXJC]; int n_jc;
    const char *pk_alias[MAXPKFK];
    const char *pk_fk[MAXPKFK];
    const char *pk_pk[MAXPKFK];
    int n_pkfk;
} mvert_t;

typedef struct {
    const char *alias;
    const char *rel;
    const char *jc;
    double val[N_RAW];       /* NaN == None */
    int present;
    int pool_id;
} slot_t;

/* ---- names blob interner: append s + NUL, return byte offset (or -1). ---- */
static int intern(nf_out_t *o, const char *s) {
    int off = o->names_len;
    int sl = (int)strlen(s);
    if (off + sl + 1 > o->names_cap) return -1;
    memcpy(o->names + off, s, (size_t)sl);
    o->names[off + sl] = '\0';
    o->names_len = off + sl + 1;
    return off;
}

static int find_vert(const mvert_t *v, int nv, const char *alias) {
    for (int i = 0; i < nv; i++)
        if (strcmp(v[i].alias, alias) == 0) return i;
    return -1;
}

/* own MCV/RANGE/NONMCV conditions (== _produce_predicate_norms_conditions, own part) */
static int build_own(const mvert_t *v, int *agg, const char **col, long *pv) {
    int m = 0;
    for (int i = 0; i < v->n_eq; i++) {
        col[m] = v->eq[i].col;
        if (v->eq[i].mcv_id >= 0) { agg[m] = 1; pv[m] = v->eq[i].mcv_id; }
        else                      { agg[m] = 3; pv[m] = -1; }
        m++;
    }
    for (int i = 0; i < v->n_ineq; i++) {
        if (v->ineq[i].range_id >= 0) {
            agg[m] = 2; col[m] = v->ineq[i].col; pv[m] = v->ineq[i].range_id; m++;
        }
    }
    return m;
}

/* PK-FK propagated conditions (== the pk_fk_info part of the same function) */
static int build_pkfk(const mvert_t *verts, int nv, const mvert_t *v,
                      const char **pk_rel, const char **pk_fk, const char **pk_pk,
                      int *pk_agg, const char **pk_col, long *pk_pv) {
    int m = 0;
    for (int k = 0; k < v->n_pkfk; k++) {
        int pi = find_vert(verts, nv, v->pk_alias[k]);
        if (pi < 0) continue;
        const mvert_t *pw = &verts[pi];
        for (int i = 0; i < pw->n_eq; i++) {
            pk_rel[m] = pw->rel; pk_fk[m] = v->pk_fk[k]; pk_pk[m] = v->pk_pk[k];
            pk_col[m] = pw->eq[i].col;
            if (pw->eq[i].mcv_id >= 0) { pk_agg[m] = 1; pk_pv[m] = pw->eq[i].mcv_id; }
            else                       { pk_agg[m] = 3; pk_pv[m] = -1; }
            m++;
        }
        for (int i = 0; i < pw->n_ineq; i++) {
            if (pw->ineq[i].range_id >= 0) {
                pk_rel[m] = pw->rel; pk_fk[m] = v->pk_fk[k]; pk_pk[m] = v->pk_pk[k];
                pk_col[m] = pw->ineq[i].col; pk_agg[m] = 2; pk_pv[m] = pw->ineq[i].range_id;
                m++;
            }
        }
    }
    return m;
}

#define FAIL(code, ...) do { snprintf(o->err, sizeof(o->err), __VA_ARGS__); return (code); } while (0)

/* -------------------------------------------------------------------------- */
int native_fetch_parsed(void *S, void *p, int p_max, nf_out_t *o) {
    o->n_stat = o->n_idx = o->n_msp = 0;
    o->names_len = 0;
    o->err[0] = '\0';
    if (p_max != N_RAW - 2) FAIL(-2, "p_max=%d unsupported (blob has %d norm columns)", p_max, N_RAW);

    /* ---------- 1. resolved model: mcv_id / range_id (compute_predicate_ids) ---------- */
    static mvert_t verts[MAXV];      /* native_fetch_parsed is serial (not reentrant) */
    int nv = cparse_num_vertices(p);
    if (nv > MAXV) FAIL(-3, "too many vertices");
    for (int vi = 0; vi < nv; vi++) {
        mvert_t *V = &verts[vi];
        V->alias = cparse_vertex_alias(p, vi);
        V->rel   = cparse_vertex_relation(p, vi);
        V->n_eq = cparse_num_equalities(p, vi);
        if (V->n_eq > MAXEQ) FAIL(-3, "too many equalities");
        for (int ei = 0; ei < V->n_eq; ei++) {
            const char *col = cparse_eq_col(p, vi, ei);
            int kind = cparse_eq_kind(p, vi, ei);
            long mcv;
            if (kind == VK_STR)
                mcv = statidx_mcv_id_str(S, V->rel, col, cparse_eq_sval(p, vi, ei));
            else if (kind == VK_INT)
                mcv = statidx_mcv_id_int(S, V->rel, col, cparse_eq_ival(p, vi, ei));
            else /* VK_FLOAT (date): MCV tables store integer values */
                mcv = statidx_mcv_id_int(S, V->rel, col, (long)cparse_eq_dval(p, vi, ei));
            V->eq[ei].col = col;
            V->eq[ei].mcv_id = mcv;
        }
        V->n_ineq = cparse_num_inequalities(p, vi);
        if (V->n_ineq > MAXINEQ) FAIL(-3, "too many inequalities");
        for (int ii = 0; ii < V->n_ineq; ii++) {
            const char *col = cparse_ineq_col(p, vi, ii);
            int kind = cparse_ineq_kind(p, vi, ii);
            int hl = cparse_ineq_has_left(p, vi, ii);
            int hr = cparse_ineq_has_right(p, vi, ii);
            long lv = 0, rv = 0;
            if (kind == VK_STR) FAIL(-8, "string range predicate on %s.%s unsupported", V->rel, col);
            if (hl) lv = (kind == VK_INT) ? cparse_ineq_left_ival(p, vi, ii)
                                          : (long)cparse_ineq_left_dval(p, vi, ii);
            if (hr) rv = (kind == VK_INT) ? cparse_ineq_right_ival(p, vi, ii)
                                          : (long)cparse_ineq_right_dval(p, vi, ii);
            V->ineq[ii].col = col;
            V->ineq[ii].range_id = statidx_range_id(S, V->rel, col, hl, lv, hr, rv);
        }
        V->n_jc = cparse_num_join_cols(p, vi);
        if (V->n_jc > MAXJC) FAIL(-3, "too many join columns");
        for (int ji = 0; ji < V->n_jc; ji++) V->jc[ji] = cparse_join_col(p, vi, ji);
        V->n_pkfk = cparse_num_pkfk(p, vi);
        if (V->n_pkfk > MAXPKFK) FAIL(-3, "too many pk-fk entries");
        for (int ki = 0; ki < V->n_pkfk; ki++) {
            V->pk_alias[ki] = cparse_pkfk_pkalias(p, vi, ki);
            V->pk_fk[ki]    = cparse_pkfk_fk(p, vi, ki);
            V->pk_pk[ki]    = cparse_pkfk_pk(p, vi, ki);
        }
    }

    /* idx output */
    for (int vi = 0; vi < nv; vi++) {
        mvert_t *V = &verts[vi];
        for (int t = 0; t < 2; t++) {
            int n = t == 0 ? V->n_eq : V->n_ineq;
            for (int i = 0; i < n; i++) {
                if (o->n_idx >= o->idx_cap) FAIL(-4, "idx_cap overflow");
                const char *col = t == 0 ? V->eq[i].col : V->ineq[i].col;
                int ao = intern(o, V->alias), co = intern(o, col);
                if (ao < 0 || co < 0) FAIL(-5, "names overflow");
                o->ix_kind[o->n_idx] = t;
                o->ix_alias_off[o->n_idx] = ao;
                o->ix_col_off[o->n_idx] = co;
                o->ix_val[o->n_idx] = t == 0 ? V->eq[i].mcv_id : V->ineq[i].range_id;
                o->n_idx++;
            }
        }
    }

    /* ---------- pool entries (join_pool_map) ---------- */
    int npe = cparse_num_pool_entries(p);
    if (npe > MAXPOOL) FAIL(-3, "too many pool entries");
    static const char *pe_alias[MAXPOOL];
    static const char *pe_col[MAXPOOL];
    static int         pe_pid[MAXPOOL];
    int maxpid = 0;
    for (int i = 0; i < npe; i++) {
        pe_alias[i] = cparse_pool_alias(p, i);
        pe_col[i]   = cparse_pool_col(p, i);
        pe_pid[i]   = cparse_pool_id(p, i);
        if (pe_pid[i] > maxpid) maxpid = pe_pid[i];
    }
    if (maxpid >= MAXPOOL) FAIL(-3, "too many pools");

    /* ---------- 1.1 most-selective (compute_predicate_selectivities) ----------
     * only needed by the tensor variant most_selective; msp_cap == 0 skips it */
    if (o->msp_cap > 0) {
        int own_agg[MAXCOND]; const char *own_col[MAXCOND]; long own_pv[MAXCOND];
        static int  out_agg[MSP_SCR];
        static int  out_col[MSP_SCR];
        static long out_pv[MSP_SCR];
        for (int vi = 0; vi < nv; vi++) {
            mvert_t *V = &verts[vi];
            int n_own = build_own(V, own_agg, own_col, own_pv);
            if (n_own == 0) continue;                       /* no SQL issued */
            for (int ji = 0; ji < V->n_jc; ji++) {
                const char *jc = V->jc[ji];
                int cnt = statidx_most_selective(S, V->rel, jc, n_own, own_agg, own_col, own_pv,
                                                 MSP_SCR, out_agg, out_col, out_pv);
                if (cnt < 0) FAIL(-6, "most_selective overflow");
                if (cnt == 0) continue;                     /* no rows -> no dict key */
                if (o->n_msp >= o->msp_cap) FAIL(-4, "msp_cap overflow");
                int kind = 0; long val = -1; int col_off = -1;
                for (int k = 0; k < cnt; k++) {
                    if (out_agg[k] == 1 || out_agg[k] == 2) {   /* first MCV/RANGE row */
                        kind = out_agg[k];
                        val  = out_pv[k];
                        col_off = intern(o, statidx_sid_str(S, out_col[k]));
                        if (col_off < 0) FAIL(-5, "names overflow");
                        break;
                    }
                }
                int ao = intern(o, V->alias), jo = intern(o, jc);
                if (ao < 0 || jo < 0) FAIL(-5, "names overflow");
                o->msp_alias_off[o->n_msp] = ao;
                o->msp_jc_off[o->n_msp]    = jo;
                o->msp_kind[o->n_msp]      = kind;
                o->msp_col_off[o->n_msp]   = col_off;
                o->msp_val[o->n_msp]       = val;
                o->n_msp++;
            }
        }
    }

    /* ---------- statistics slots, one per (alias, join col) ---------- */
    static slot_t slots[MAXV * MAXJC];
    int ns = 0;
    for (int vi = 0; vi < nv; vi++) {
        mvert_t *V = &verts[vi];
        for (int ji = 0; ji < V->n_jc; ji++) {
            slot_t *sl = &slots[ns++];
            sl->alias = V->alias; sl->rel = V->rel; sl->jc = V->jc[ji];
            sl->present = 0; sl->pool_id = -1;
            for (int c = 0; c < N_RAW; c++) sl->val[c] = NAN;
            for (int i = 0; i < npe; i++)
                if (strcmp(pe_alias[i], V->alias) == 0 && strcmp(pe_col[i], V->jc[ji]) == 0) {
                    sl->pool_id = pe_pid[i]; break;
                }
            if (sl->pool_id < 0) FAIL(-9, "no pool for %s.%s", V->alias, V->jc[ji]);
        }
    }

    /* ---------- 2. predicate norms (fetch_predicate_norms) ---------- */
    {
        int own_agg[MAXCOND]; const char *own_col[MAXCOND]; long own_pv[MAXCOND];
        const char *pk_rel[MAXCOND], *pk_fk[MAXCOND], *pk_pk[MAXCOND], *pk_col[MAXCOND];
        int pk_agg[MAXCOND]; long pk_pv[MAXCOND];
        double out12[N_RAW];
        int si = 0;
        for (int vi = 0; vi < nv; vi++) {
            mvert_t *V = &verts[vi];
            int n_own = build_own(V, own_agg, own_col, own_pv);
            int n_pk  = build_pkfk(verts, nv, V, pk_rel, pk_fk, pk_pk, pk_agg, pk_col, pk_pv);
            for (int ji = 0; ji < V->n_jc; ji++, si++) {
                slot_t *sl = &slots[si];
                int rc = statidx_predicate_norms(S, V->rel, sl->jc, p_max,
                                                 n_own, own_agg, own_col, own_pv,
                                                 n_pk, pk_rel, pk_fk, pk_pk, pk_agg, pk_col, pk_pv,
                                                 out12);
                if (rc != -1) {     /* -1: no conditions -> no SQL -> key absent */
                    sl->present = 1;
                    for (int c = 0; c < N_RAW; c++) sl->val[c] = out12[c];
                }
            }
        }
    }

    /* ---------- 3. join-pool domain sizes (compute_join_pool_domain_sizes) ---------- */
    static long domain[MAXPOOL];
    static int  has_pool[MAXPOOL];
    for (int pid = 0; pid <= maxpid; pid++) { domain[pid] = -1; has_pool[pid] = 0; }
    for (int k = 0; k < ns; k++) has_pool[slots[k].pool_id] = 1;
    for (int pid = 0; pid <= maxpid; pid++) {
        if (!has_pool[pid]) continue;
        long best = 0; int found = 0;
        for (int k = 0; k < ns; k++) {
            slot_t *sl = &slots[k];
            if (sl->pool_id != pid) continue;
            if (sl->present) {                       /* int(statistics[(a,c)][0]) */
                double l0 = sl->val[0];
                if (isnan(l0) || isinf(l0)) FAIL(-7, "int(l0) of predicate norms of %s.%s is NULL/inf (Python path raises)", sl->alias, sl->jc);
                long iv = (long)l0;
                if (!found || iv < best) { best = iv; found = 1; }
            }
            double base12[N_RAW];                    /* NOPRED ORDER BY pvid DESC LIMIT 1 */
            if (statidx_base_full(S, sl->rel, sl->jc, p_max, base12) != 1)
                FAIL(-7, "no NOPRED row for %s.%s (Python path asserts)", sl->rel, sl->jc);
            if (isnan(base12[0]) || isinf(base12[0])) FAIL(-7, "NOPRED l0 of %s.%s is NULL/inf", sl->rel, sl->jc);
            long iv = (long)base12[0];
            if (!found || iv < best) { best = iv; found = 1; }
        }
        domain[pid] = found ? best : -1;
    }

    /* ---------- 4. base norms (fetch_base_norms) + emit ---------- */
    for (int k = 0; k < ns; k++) {
        slot_t *sl = &slots[k];
        long prefix = domain[sl->pool_id];
        double norms[N_RAW];
        if (statidx_base_safe(S, sl->rel, sl->jc, prefix, p_max, norms) != 1)
            FAIL(-7, "no NOPRED row with pred_value_id >= %ld for %s.%s (Python path asserts)", prefix, sl->rel, sl->jc);
        if (sl->present) {
            for (int c = 0; c < N_RAW; c++) {
                double a = norms[c], b = sl->val[c];
                if (isnan(a) || isnan(b)) FAIL(-7, "min() with a NULL norm for %s.%s col %d (Python path raises)", sl->alias, sl->jc, c);
                sl->val[c] = (b < a) ? b : a;          /* Python min(a, b) */
            }
        } else {
            sl->present = 1;
            for (int c = 0; c < N_RAW; c++) sl->val[c] = norms[c];
        }
        if (o->n_stat >= o->stat_cap) FAIL(-4, "stat_cap overflow");
        int ao = intern(o, sl->alias), co = intern(o, sl->jc);
        if (ao < 0 || co < 0) FAIL(-5, "names overflow");
        o->st_alias_off[o->n_stat] = ao;
        o->st_col_off[o->n_stat]   = co;
        memcpy(o->st_norm + (size_t)o->n_stat * N_RAW, sl->val, sizeof(double) * N_RAW);
        o->n_stat++;
    }
    return 0;
}
