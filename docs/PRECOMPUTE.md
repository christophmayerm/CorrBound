# Table 2: precompute time of CorrBound-d/-e and LpBound

## What is measured

**CorrBound-d / CorrBound-e** (`scripts/build_tensors.py`, keys in
`results/<dir>/precompute/<bench>/tensor_time.json`). The time covers the work on the *extracted*
degree vectors:

| step | key | contents |
|---|---|---|
| k-way decomposition, per rank R | `decomposition_s[R]` | greedy column weights (sum over all 3- to 6-way relation subsets of the products of column sums), sort, truncation to the R heaviest columns, Hölder supplements (l3/l4/l5 norms of the dropped columns), cast to the pickle's integer type |
| 2-way SVD, shared by all ranks | `svd_factorization_s` | exact Gram matrix X Xᵀ, top-k eigendecomposition (JOBlight k = 1000; STATS users_id 1000, posts_id 1500), scaling, float32 cast, for all join variables |

```
corrbound_d_precompute_s[R] = decomposition_s[R] + svd_factorization_s     (Table 2: R = 250000 JOBlight, 15000 STATS)
corrbound_e_precompute_s    = decomposition_s[9000000] + svd_factorization_s
```

Not included, but recorded next to these keys: the degree-vector extraction
(`duckdb_extraction_s` = `mcv_dump_s` + `degree_vectors_s`, the DuckDB queries, + `svd_parts_s.degree_vectors_s`,
the 2-way row order: about 1 s of reordering, or the DuckDB queries with `--two-way-source db`),
the pickle writes (`save_s[R]`, `svd_parts_s.save_s`) and the end-to-end build time of a rank
(`total_s_R<R>`). With `--repeat N` both timed steps run N times; the keys hold the minimum and
`decomposition_runs_s` / `svd_factorization_runs_s` hold every run.

**LpBound** (`scripts/build_statistics.py`, `statistics_time.json`): `lp_norm_statistics_s`, the
DuckDB build of the lp-norm statistics tables. The join-correlation norms (`corr_norms_s`) are
reported separately in the Table 2 caption.

## Commands

```bash
.venv/bin/python scripts/build_tensors.py --benchmark stats joblight               # pickles + tensor_time.json + sizes.json
.venv/bin/python scripts/build_tensors.py --benchmark stats joblight --repeat 2    # same, timed steps best of 2
.venv/bin/python scripts/build_statistics.py --benchmark stats joblight --repeat 2 # LpBound row, best of 2
.venv/bin/python scripts/make_tables.py --source reproduced                        # tables/table2_precompute_space.tex
```

Options of `build_tensors.py` that concern this measurement: `--threads N` (BLAS threads of the
eigendecomposition, default min(12, #cpus); the Gram matrix and the k-way step use up to 2N Python
threads), `--impl {fast,paper}` (k-way decomposition code), `--svd-solver {dense,dense-evr,arpack}`,
`--svd-no-dedup`, `--two-way-source {kway,db}`.

## Implementation

- **k-way decomposition** (`corrbound.tensor.data_preparation.tensor_decomp_greedy_fast`): the same
  arithmetic as the original `tensor_decomp_greedy` (bit-identical column weights, the same
  argsort, the same int64 supplement sums), but each degree-vector matrix is read
  once, and the relations run in parallel threads. The pickles are **byte-identical** to those of
  the original implementation (`--impl paper`): md5 checked for all 7 ranks of JOBlight and STATS.
- **2-way vectors**: the 2-way step needs the same degree vectors in another row order;
  `two_way_vectors_from_kway` takes them from the k-way build instead of querying DuckDB a
  second time (X and the row maps are identical to the queried ones, checked on both benchmarks).
- **2-way SVD** (`corrbound.tensor.data_preparation_svd.svd_embed`, `solver="dense"`): exact
  integer Gram matrix in row blocks on parallel threads, then LAPACK `dsyevd`; identical rows of X
  are merged first (with multiplicities c, the eigenpairs of diag(√c) G diag(√c) give those of
  X Xᵀ; STATS users_id 5740 → 5109 rows, posts_id 3651 → 3346, JOBlight has 20 duplicates and is
  left as is). This is the same decomposition as ARPACK `svds` (the original implementation) up to eigenvector
  signs and solver tolerance. Checked with the accuracy experiment
  (`benchmarks.experiments.accuracy_acyclic_tensor`) against 2-way pickles built without the row
  merging: JOBlight R=250000 and R=9000000 identical estimates; STATS R=15000 and R=9000000 max
  |Δlog2| = 1.7e-7 (float32 rounding of the embedding).

## Measured (this host: 2x Xeon Silver 4214, 48 threads, shared; 2026-09-24)

`results/reproduced/precompute/<bench>/` (best of 2, `--repeat 2`, 12 BLAS threads, load average 4–6):

| | JOBlight | STATS |
|---|---|---|
| **CorrBound-d time** (paper) | **69.5 s** (155.71) | **12.2 s** (24.81) |
| **CorrBound-e time** (paper) | **69.3 s** (122.69) | **12.1 s** (19.98) |
| decomposition, d / e | 5.5 / 5.3 s | 0.90 / 0.79 s |
| 2-way SVD factorization (runs) | 64.0 s (64.0, 75.9) | 11.3 s (11.3, 11.3) |
| … with the pickle writes, d / e | 70.8 / 74.3 s | 13.0 / 13.6 s |
| DuckDB degree-vector extraction (not in Table 2) | 365 s | 81 s |
| **LpBound time** (paper), best of 2 | **23.4 s** (12.88) | **37.6 s** (27.84) |

All runs of the same code on this host: JOBlight d 69.5–78.9 s, e 69.3–78.2 s; STATS d 10.9–12.2 s,
e 10.8–12.1 s (load 5–10). The eigendecomposition is memory-bandwidth bound: 8, 12 and 24 BLAS
threads gave 58–68 s for JOBlight (10568 x 10568).

**LpBound** is bound by DuckDB 1.3.2 on this host (the paper used DuckDB 0.10.1): the STATS build
runs ~1,350 statements one by one, and `--duckdb-threads` 8 / 24 / 48 and
`--duckdb-memory-limit 64GB` gave 36.7–37.4 s (default settings: 36.6–37.9 s). JOBlight: 23.4–24.1 s.

**Whole build** (`build_tensors.py`, all 7 ranks + 2-way, one run, default options):
STATS 105 s (peak RSS 2.2 GB), JOBlight 489 s = 8.2 min (peak RSS 7.9 GB), of which the DuckDB
extraction is 82 s / 367 s. With `--repeat 2`: 122 s / 631 s.
`build_statistics.py`: STATS 75 s per pass (lp-norm 37.6 + corr norms 36.8), JOBlight 23.6 s + 34 s
DB copy.
