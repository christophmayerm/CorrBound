# Reproducibility notes

This is the long-form appendix to the [README](../README.md). It describes how the reproduction was
done and compares every figure and table with the paper: which numbers agree, and by how much the
others differ.

- The numbers come from the output files of our runs, on the host described in the README (2x Xeon
  Silver 4214, 48 hardware threads, shared with other users).
- Result files are under `results/reproduced/` (written by the scripts, not in git; our run is in the
  snapshot `results/authors_run_2026-09-24/`) and `results/paper/` (shipped).
- `|Δlog2|` is `|log2 max(1, est_ours) − log2 max(1, est_paper)|`.
- "Differs" means a relative difference of more than 1% unless a tolerance is given.

## Contents

1. [Methodology](#1-methodology)
2. [Build order and tensor configuration](#2-build-order-and-tensor-configuration)
3. [Fig 1: acyclic estimates](#3-fig-1-acyclic-estimates)
4. [Fig 4: rank sweep](#4-fig-4-rank-sweep)
5. [Table 1 and Fig 4: timing](#5-table-1-and-fig-4-timing)
6. [Table 2: precompute time and space](#6-table-2-precompute-time-and-space)
7. [Fig 5 and Table 3: PostgreSQL](#7-fig-5-and-table-3-postgresql)
8. [Fig 2 and Fig 3](#8-fig-2-and-fig-3)
9. [Optimized path: parity](#9-optimized-path-parity)
10. [Environment differences](#10-environment-differences)
11. [Code changes made while packaging](#11-code-changes-made-while-packaging)
12. [Notes on the code](#12-notes-on-the-code)

## 1. Methodology

### Paper results (`results/paper/`)

- **How they were collected.** The files were collected from the authors' working repositories by
  `scripts/collect_paper_results.py` and renamed to one scheme. Values are copied verbatim; only
  headers are renamed or columns selected.
- **CorrBound's own files.** CorrBound was developed inside the LpBound code base, so its paper-run
  files are named `lpbound_*` in the source repositories.
- **Where to look.** `docs/PAPER_RESULTS_MANIFEST.md` lists every file with its source path and the
  notebook that reads it.
- **Numbers printed in the paper.** Table 1, Table 2 and the Fig 4 labels were transcribed from the PDF
  into `results/paper/paper_numbers.json`.

### What "reproduced" means per item

| item | verdict | criterion |
|---|---|---|
| LpBound estimates (Fig 1) | identical | max \|Δlog2\| 2.8e-14 (JOBlight), 1.4e-14 (STATS) |
| Fig 1 STATS CorrBound-d/-e | reproduced | 0/146 queries differ at 6 of the 7 ranks (incl. R=15k and R=9M), 1/146 at R=30k |
| Fig 1 JOBlight CorrBound-d/-e | reproduced | 68/70 queries within 1% at R=250k and R=9M; equal medians at R=250k |
| Fig 1 CorrBound-s | randomized; compared by median error | per-query values depend on the hash seed: the JOBlight paper median lies inside our seed range, the STATS one (6.37) just below it (6.43–9.23); our seed-0 medians lie inside the paper's IQR |
| Fig 2 (CorrBound-e, LpBound) | identical | 400/400 within 1e-9 relative |
| Fig 3 (CorrBound-s pre-filtered) | identical | max \|Δlog2\| ≤ 8.5e-14 |
| Fig 4 | same trend, sizes match | GIP labels below the paper's (§4, §5) |
| Table 1 | all CorrBound times below the paper's | kernel-only GIP + C++ LP (§5) |
| Table 2 | space matches; CorrBound-d/-e time below the paper's | LpBound and CorrBound-s build times longer (§6) |
| Fig 5 / Table 3 | same picture on PostgreSQL 18.3 | 6/8 Q68 plans identical; ranking preserved (§7) |

### Timing methodology

- **Load.** The host was shared. The 1-minute load average from other users' jobs was 1–45 during
  our runs (1–10 during the Table 1 and Table 2 timings), and every timing JSON records it (`load_avg`,
  `loadavg_before/after`, `Load1` per PostgreSQL execution).
- **GIP (Table 1, Fig 4 labels).** Kernel time of the generalized inner products of a query and all
  its connected subqueries: the native C kernels for CorrBound-d/-e (8 OpenMP threads), a NumPy batch
  kernel for CorrBound-s (1 thread). Per query, one untimed warm-up call and the fastest of 10 timed
  calls; the table shows the mean over the queries (§5, `docs/ESTIMATION_TIME.md`).
- **LP (Table 1).** The C++ HiGHS runner solves all subquery LPs of a query in parallel, with 24
  OpenMP threads and `OMP_WAIT_POLICY=active`, after an untimed warm-up pass.
  - Per query we take the median of 10 runs × 3 invocations; the table shows the mean over queries.
  - Every LP is exported from the Python path and re-solved for parity: the runner's `--sequential`
    estimates must equal the Python/GLOP optimum. 0 failures.
- **Optimized native path.** Native: best of 5 per query. LP: median of 10 runs, minimum over 3
  invocations. 8 threads. The same run records the Python implementation's wall time including Python
  overhead (best of 3 per step). A run is flagged `saturated` when the peak load reaches 85% of the
  hardware threads.
- **Precompute.** CorrBound-d/-e: best of 2 runs of the timed steps (`build_tensors.py --repeat 2`);
  LpBound: best of 2 statistics builds; the SM precompute is the median of 3; CorrBound-s: single runs.

## 2. Build order and tensor configuration

**Build order.**
- A tensor pickle row (a degree vector, or its compressed form) is addressed by the *id* of a
  predicate value: an MCV id or a histogram-bucket id. At estimation time these ids come from the
  DuckDB tables `*_mcv` and `*_histogram`, which the statistics build writes.
- `scripts/build_tensors.py` (default `--mcv-source db`) therefore reads the MCV and histogram tables of
  the database itself (dumped to `output/tensor_objs/mcv_dump/`) and builds the pickles from them. The
  pickles belong to one statistics build, and so do all artifacts derived from them (native blobs,
  LP JSON exports).
- `reproduce.sh` fixes the order: statistics → tensors → estimators → native blobs → LP exports →
  LP timing → optimized path. It refuses `--skip-tensors` when it rebuilds the statistics in the same
  run. `run_estimation_optimized.py` and the accuracy experiment re-export the native blobs when their
  inputs change.

**Tensor code configuration:**
1. **Histogram buckets** use an inclusive lower bound (`>= lower`) in `src/corrbound/tensor/db_stats.py`,
   as the norms (`sql_norms_computation.py`) and `db_joblight.py` do (changed from `> lower`).
2. **2-way SVD ranks.** Rank 1000 for JOBlight (`movie_id`), and 1000 / 1500 for STATS
   (`users_id` / `posts_id`), the paper's ranks (previously a fixed 1500). The 2-way pickles are
   40.82 / 43.14 MB (1 MB = 2^20 bytes), as in the paper. The factorization is an exact Gram matrix plus a
   dense LAPACK eigendecomposition (`--svd-solver dense`, the default; `docs/PRECOMPUTE.md`), which
   computes the same top-k decomposition as ARPACK `svds` up to the sign of the eigenvectors and the
   solver tolerance; `--svd-solver arpack` remains available.

**Tensor configuration** (`corrbound.tensor.tensor`, `CompressedTensor(..., variant=...)`, env
`CORRBOUND_TENSOR_VARIANT`; default `all`, the paper's configuration). For each join column of a relation
the candidate degree vectors are:
- one per predicate of the relation: the MCV row of an equality, the histogram-bucket row of a (merged)
  range, or the unconstrained row if the predicate value has neither;
- the unconstrained degree vector.

Every 2- to 5-way generalized inner product is the minimum over all combinations of the candidates of
its members; each combination is an upper bound. The native C path (`tensor_ip_full_cand` in
`src/corrbound/native/tensor_ip.c`) implements the same rule and is checked against it (§9).

## 3. Fig 1: acyclic estimates

### CorrBound-d / -e

The shipped Fig 1 inputs are `results/paper/accuracy_acyclic/<bench>/corrbound_d_<bench>_R{250000|15000}.csv`
and `corrbound_e_<bench>.csv` (R = 9M); the manifest names the notebook that reads them.

| | differ > 1% | max \|Δlog2\| | median error, ours / paper |
|---|---|---|---|
| JOBlight R=250k (CorrBound-d) | 2/70 (Q68, Q69: 1.2367e7 vs. 1.1662e7 each) | 0.085 | 2.649 / 2.649 |
| JOBlight R=9M (CorrBound-e) | 2/70 (Q68: 1,312,939 vs. 1,067,496; Q69: 728,351 vs. 375,523) | 0.956 | 1.450 / 1.440 |
| STATS R=15k (CorrBound-d) | 0/146 | 7.9e-4 | 5.088 / 5.088 |
| STATS R=9M (CorrBound-e) | 0/146 | 1.4e-14 | 2.108 / 2.108 |

The shipped STATS files cover all 7 ranks of the rank sweep; the reproduction matches all of them:

| STATS rank | 5k | 10k | 15k | 20k | 25k | 30k | 9M |
|---|---|---|---|---|---|---|---|
| queries differing | 0/146 | 0/146 | 0/146 | 0/146 | 0/146 | 1/146 (Q23, +2.1%) | 0/146 |
| max \|Δlog2\| | 8.4e-5 | 2.7e-4 | 7.9e-4 | 3.8e-4 | 0.014 | 0.030 | 1.4e-14 |
| median error, ours / paper | 6.343 / 6.343 | 5.832 / 5.832 | 5.088 / 5.088 | 3.818 / 3.818 | 3.363 / 3.363 | 3.200 / 3.200 | 2.108 / 2.108 |

`compare_with_paper.json` in `accuracy_acyclic/<bench>/` records these comparisons per run, and
`COMPARISON.md` lists them.

### LpBound and the competitors

- **LpBound** is identical on both benchmarks. Its median errors are 6.501 (JOBlight) and 30.804
  (STATS), as in the paper files.
- **UCISketch** (5x100k) returns negative estimates on 4/70 JOBlight and 27/146 STATS queries. As in
  the paper, they are set to 1.
- **The competitor boxes** are drawn from the shipped files.

### CorrBound-s

The Fast-AMS hash seeds come from torch's random generator, so per-query estimates depend on the
seed. `scripts/run_sketches.py --seed 0` (the default) is bit-identical
across runs and thread counts. An independent re-run on 2026-09-24 gave the same seed-0 comparison
statistics for both benchmarks.

| | paper | ours, seed 0 | ours, seeds 0–4 | \|Δlog2\| to paper: median / q90 / max | \|Δlog2\| between our seeds: median / q90 / max |
|---|---|---|---|---|---|
| STATS 5x512, median error | 6.37 (IQR 1.91–56.9) | 9.23 (IQR 2.31–51.3) | 6.43–9.23 | 0.25 / 2.27 / 6.28 | 0.28 / 2.41 / 9.79 |
| JOBlight 5x4096, median error | 1.67 (IQR 0.94–4.36) | 1.75 (IQR 0.91–3.48) | 1.37–1.86 | 0.41 / 1.28 / 3.83 | 0.35 / 1.75 / 8.89 |

The JOBlight paper median (1.67) lies inside our seed range (1.37–1.86). The STATS paper median
(6.37) lies just below it (6.43–9.23). Our seed-0 medians lie inside the paper's IQR on both
benchmarks. Seed 0 is deterministic: a `--quick --with-sketches` run gives the snapshot's STATS
seed-0 estimates exactly.

## 4. Fig 4: rank sweep

The reproduction uses the same code and pickles as Fig 1 at every rank.

| rank | 50k | 100k | 250k | 500k | 750k | 1M | 9M |
|---|---|---|---|---|---|---|---|
| retained rank-1 tensors | 1.98% | 3.96% | 9.89% | 19.78% | 29.66% | 39.55% | 100% |
| median error, ours | 2.817 | 2.740 | 2.649 | 2.556 | 2.163 | 2.050 | 1.450 |
| space, ours (MB) | 69.41 | 87.21 | 132.33 | 196.68 | 254.47 | 308.14 | 555.51 |
| space, paper (MB) | 66.41 | 87.21 | 132.33 | 196.68 | 254.46 | 308.14 | 555.50 |
| GIP ms, ours (8 threads / 1 thread) | 0.13 / 0.77 | 0.24 / 1.50 | 0.54 / 3.70 | 1.09 / 7.70 | 1.70 / 11.84 | 2.28 / 15.61 | 5.63 / 35.90 |
| GIP ms, paper | 3.2 | 4.57 | 8.48 | 14.57 | 20.6 | 26.2 | 59.13 |

- Errors are floored at 1 for the plot; the medians are computed the same way.
- The error falls as the rank grows, as in the paper's Fig 4.
- **Space** = k-way pickle + 2-way SVD pickle (40.82 MB), with 1 MB = 2^20 bytes. Our pickles match
  the paper's numbers to 0.01 MB, except R=50k (69.41 vs. 66.41). When `make_tables.py` and
  `make_figures.py` read `results/paper/`, they show the printed numbers (`paper_reported_mb` in
  `results/paper/precompute/*/sizes.json`).

## 5. Table 1 and Fig 4: timing

### GIP (the "a" in "a + b")

What is timed (`docs/ESTIMATION_TIME.md` has the details):
- **CorrBound-d/-e**: after the accuracy experiment has computed the estimates of a rank, it computes
  every query's generalized inner products again with the native C kernels (`libcorrnative.so`,
  `src/corrbound/tensor/gip_timing.py`) and times only the GIP phase inside C: the candidate rows of every
  (alias, join column), the 2-way SVD dots, the 3- to 5-way kernels and the minimum per relation subset.
  SQL parsing, statistics and predicate-id lookups, result copy-out and all Python are excluded.
  8 OpenMP threads; one warm-up call, then the fastest of 10 calls per query.
- **CorrBound-s**: a NumPy batch kernel with the same arithmetic as the torch code (elementwise products,
  row sums, median over the hash rows), single thread, fastest of 10 calls per query; the sketch matrices
  are looked up before timing.
- **Parity.** Every native value is compared with the Python implementation's value for the same query:
  3- to 5-way values are identical; 2-way values differ by at most 1.8e-6 relative (float64 vs. float32
  accumulation); no value is missing. CorrBound-s: 0 of 601 (JOBlight) and 1,569 (STATS) joins differ
  from torch.
- The Python implementation's wall time including Python overhead (first call per query) is kept in
  the same JSON (`python_paper_path`, `python_torch_path`).

Mean ms per query over the 70 / 146 queries (2026-09-24, load 1.3–3.0):

| | ours, 8 threads | ours, 1 thread | paper |
|---|---|---|---|
| JOBlight CorrBound-d (R=250k) | 0.54 | 3.70 | 8.48 |
| JOBlight CorrBound-e (R=9M) | 5.63 | 35.9 | 59.13 |
| STATS CorrBound-d (R=15k) | 0.14 | 0.69 | 3.57 |
| STATS CorrBound-e (R=9M) | 0.53 | 3.62 | 5.97 |
| JOBlight CorrBound-s (5x4096) | 0.52 (1 thread) | | 1.9 |
| STATS CorrBound-s (5x512) | 0.11 (1 thread) | | 1.08 |

STATS at the other ranks (8 threads): R = 5k / 10k / 20k / 25k / 30k: 0.082 / 0.118 / 0.163 / 0.178 /
0.200 ms. JOBlight at all ranks: §4.

### LP (the "b" in "a + b")

Mean over queries of the per-query median, in ms; the C++ HiGHS 1.7.2 runner with 24 threads
(2026-09-24 13:37–13:39; load 1.4 before the first runner call, 6.6–10.2 afterwards, mostly from the
runner's own spinning threads):

| | JOBlight (paper) | STATS (paper) |
|---|---|---|
| LpBound | 0.23 (1.5) | 0.34 (1.6) |
| CorrBound-d | 0.29 (0.74) | 0.49 (0.96) |
| CorrBound-e | 0.27 (0.75) | 0.46 (0.96) |
| CorrBound-s | 0.27 (0.74) | 0.39 (0.94) |

- **Our LP part is faster than the paper's.** It uses the same HiGHS version in a newer runner:
  - one warm HiGHS instance per thread, reused across LPs;
  - presolve off;
  - spinning OpenMP waits;
  - JSON parsing outside the timer.
- **The LPs** are exported from the Python path with the default tensor configuration
  (`export_lps.py` records `tensor_variant` in `export_report.json`), re-solved with HiGHS and checked
  against the Python/GLOP optimum: all exports have `parity_ok=True`.
- **CorrBound-s has LPs of its own** (`export_lps.py` and `run_lp_timing.py --variant corrbound_s`).
  They are built from the seed-0 sketches with the join-correlation norms off, as in the paper's sketch
  runs, and have only 2-way and 3-way inner-product rows. On STATS they are therefore smaller than
  CorrBound-d's (51 vs. 81 rows on average) and faster; on JOBlight, where CorrBound-d has no
  correlation-norm rows, both have ~40 rows. Without `--with-sketches`, the table shows CorrBound-d's LP
  time for CorrBound-s as a placeholder, and its caption says so.
- **LpBound's paper values** (1.5 / 1.6 ms) are the values printed in the paper. With this package's
  runner, LpBound's LPs (mean rows 37 on JOBlight, 47 on STATS; CorrBound-d: 41 / 81) take
  0.23 / 0.34 ms.

### Threads and saturation

- The native k-way kernels and the LP runner use OpenMP. With more threads than idle cores, they
  become 10–100x slower.
- When the host was saturated (1-min load ≥ ~43 of 48), every LP query took ~11.8 ms regardless of
  the thread count. Three minutes later, at load 33, the same command took 0.2 ms.
- `run_estimation_optimized.py` therefore warns and records `"saturated": true` in that case. Its
  default `--threads auto` picks half of the idle hardware threads.
- Timing scripts set `OPENBLAS_NUM_THREADS=1`. Idle-spinning OpenBLAS threads otherwise inflate the
  native GIP from ~0.1 ms to 10–30 ms.

## 6. Table 2: precompute time and space

### What the CorrBound-d/-e time covers

`scripts/build_tensors.py` records the components in `tensor_time.json` (`docs/PRECOMPUTE.md`). The
Table 2 value is the processing of the degree vectors after their extraction from DuckDB:

```
corrbound_d_precompute_s[R] = decomposition_s[R] + svd_factorization_s     (R = 250000 JOBlight, 15000 STATS)
corrbound_e_precompute_s    = decomposition_s[9000000] + svd_factorization_s
```

- `decomposition_s[R]`: greedy column weights over all 3- to 6-way relation subsets, sort, truncation
  to the R heaviest columns, Hölder supplements, cast to the pickle's integer type.
- `svd_factorization_s`: exact Gram matrix, top-k eigendecomposition, scaling and float32 cast, for all
  join variables of the 2-way embeddings.
- Not included, recorded next to them: the DuckDB degree-vector extraction (`duckdb_extraction_s`) and
  the pickle writes (`save_s`).

| component (s), best of 2 | STATS | JOBlight |
|---|---|---|
| decomposition, d / e | 0.90 / 0.79 | 5.54 / 5.30 |
| 2-way SVD factorization | 11.29 | 63.96 |
| **CorrBound-d** (paper) | **12.19** (24.81) | **69.50** (155.71) |
| **CorrBound-e** (paper) | **12.08** (19.98) | **69.26** (122.69) |
| DuckDB extraction (not in the table) | 81 | 365 |

- Measured 2026-09-24 at load 4–6 with 12 BLAS threads; other runs of the same code gave JOBlight
  69–79 s and STATS 11–12 s. The JOBlight eigendecomposition (10,568 x 10,568) is memory-bandwidth
  bound; 8, 12 and 24 threads gave 58–68 s.
- The k-way decomposition (`tensor_decomp_greedy_fast`) performs the same arithmetic as the original
  `tensor_decomp_greedy` and writes byte-identical pickles (`--impl paper` runs the original).
- **Correlation norms are not added.** They take 36.8 s on STATS and 0.2 s on JOBlight, and the
  caption lists them separately.

### LpBound

- **Time.** The time is that of the lp-norm statistics (`lp_norm_statistics_s` in
  `statistics_time.json`), best of 2: 23.38 s on JOBlight (paper 12.88) and 37.65 s on STATS (27.84).
  - The build is bound by DuckDB 1.3.2 on our host (the paper used DuckDB 0.10.1): the STATS build runs
    ~1,350 statements one by one. DuckDB `threads` 8 / 24 / 48 and `memory_limit` 64GB gave 36.7–37.4 s.
  - The build runs on a temporary copy of the database; the copy time (~34 s for JOBlight) is not
    included.
- **Space.** LpBound's space for JOBlight and STATS is not measured by any script. The table shows
  the paper's 1.25 / 4.76 MB (†).

### SM (DBLP)

Median of 3 timed passes:

| | ours | paper |
|---|---|---|
| LpBound time | 14.04 s | 10.74 s |
| LpBound space | 0.3349 MB (the statistics pickle, 334,918 B, the same size as the authors' file) | 0.34 MB |
| CorrBound time (LpBound + 5.04 s of degree vectors) | 19.08 s | 19.73 s |
| CorrBound space (stats pickle + in-memory CSR of the 225 × 317,080 degree vectors with 1-byte values) | 7.2804 MB | 7.28 MB |

- The correlation norms (11.1 s, 0.6 MB) are not included in these numbers.
- In the paper, all CorrBound variants share the SM value.

### CorrBound-s

| | JOBlight | STATS |
|---|---|---|
| space, ours | 57.24 MiB | 71.44 MiB |
| space, paper | 57.24 | 71.41 |
| sketch build time, ours (single runs, 4 torch threads) | 87.1 s; re-run at load ~15: 85.6 s (seeds 1–4: 87.5–90.6 s) | 144.1 s; re-run at load ~10: 105.1 s (seeds 1–4: 123.9–129.4 s) |
| sketch build time, paper | 64.10 s | 90.38 s |

- STATS space depends slightly on the hash seed, which decides whether each sketch matrix is stored
  sparse or dense.
- The build is dominated by DuckDB group-by queries. On the loaded host, 24 torch threads made the
  STATS build *slower* (243 s) than 4 threads (127 s).

## 7. Fig 5 and Table 3: PostgreSQL

### Setup differences

- **Server.** PostgreSQL 18.3 with pg_hint_plan 1.8.0 (a pre-existing local server), not 13.14 with
  the PG13 branch. The planners differ, for example in cost constants and parallel plan choices.
- **Settings.**
  - Memoize, which PostgreSQL 13 does not have, was disabled.
  - JIT is not compiled into the server; the paper's PG13 default is `jit = on`.
  - Same session settings as the paper otherwise: `work_mem` 2 GB, `effective_cache_size` 32 GB,
    6 parallel workers, 2 per gather (0 for "off"). `shared_buffers` is 4 GB.
- **Database.** The full `imdb` database, last analyzed in July 2026, not `imdblight` with the
  paper's ANALYZE.
- **Runs.** No OS cache drop or server restart between runs; the paper's code did both with sudo.
  Before timing, one warm-up execution per query. Estimator order rotated. 3 runs; all 840 timed
  executions `ok`.
- **Absolute times.** Per query, the median absolute times are 1.07x (TrueCard; IQR 0.98–1.14), 1.03x
  (LpBound) and 1.06x (Postgres) the shipped PostgreSQL 13.14 times.
- **The Docker service** (`docker/postgres`, PostgreSQL 13 + pg_hint_plan PG13) is the reference
  setup. It was validated statically and not run (§10).

### Which estimates are injected

- **CorrBound-d and LpBound** come from the accuracy run:
  `results/reproduced/accuracy_acyclic/joblight/subqueries/{corrbound_d_joblight_R250000,lpbound_joblight}_subqueries.csv`
  (`--core`/`--full` write them in the `accuracy_subq_joblight` step). Without them, the script
  computes CorrBound-d's subquery estimates with the Python path and takes LpBound's from
  `results/paper/accuracy_acyclic/joblight/subqueries/`.
- **TrueCard** comes from `results/paper/accuracy_acyclic/joblight/subqueries/`.

### The snapshot's run

PostgreSQL 18.3, 2026-09-24 05:39–07:24 (warm-up 7 min, runs 33 / 30 / 34 min, Q68 plans 1 min),
load 11–15 at the run boundaries (`Load1` per execution 11–30); 840 timed executions, all `ok`.
- It injected the CorrBound-d and LpBound subquery estimates of the accuracy run. They agree with the
  snapshot's `accuracy_acyclic/joblight/subqueries/` files on all 696 subqueries to within 0.5% (max
  |Δlog2| 0.0072; Q68's `MK ⋈ T` estimate is 339, true 199).
- Files, in `results/authors_run_2026-09-24/evaluation_time/joblight/`: the per-query means
  `{truecardinality,corrbound_d,lpbound,postgres}_evaluation_time.csv`, every execution in
  `*_evaluation_time_runs.csv`, `evaluation_run_info.json` (settings, load samples, `fig5_summary`)
  and `q68_plans.json` / `.md`.
- `run_postgres_evaluation.py --what summary --results-dir results/authors_run_2026-09-24` prints the
  bucket medians below from these files, without a database. `COMPARISON.md` shows the first block of
  the Fig 5 table and Table 3; `figures/authors_run_2026-09-24/fig5_*` and
  `tables/authors_run_2026-09-24/table3_*` are drawn from the same files.

### Fig 5

Median of Runtime(estimator) / Runtime(TrueCard) per TrueCard-runtime bucket:

| estimator | ≤ 0.1 s | (0.1, 1] | (1, 10] | (10, 100] | > 100 s |
|---|---|---|---|---|---|
| buckets from this run's TrueCard (n = 13/18/33/5/1) | | | | | |
| CorrBound-d | 0.96 | 1.00 | 1.00 | 0.98 | 0.98 |
| LpBound | 1.00 | 1.00 | 1.00 | 0.97 | 0.96 |
| Postgres | 1.03 | 1.01 | 1.01 | 1.04 | 1.40 |
| buckets from the shipped TrueCard times (n = 15/15/35/4/1, as in the paper) | | | | | |
| CorrBound-d | 0.97 | 1.00 | 1.00 | 0.97 | 0.98 |
| LpBound | 1.01 | 1.00 | 1.00 | 0.96 | 0.96 |
| Postgres | 1.03 | 1.03 | 1.00 | 1.04 | 1.40 |
| shipped PostgreSQL 13.14 files (TrueCard, LpBound, Postgres) | | | | | |
| LpBound | 1.08 | 0.99 | 1.00 | 0.97 | 0.99 |
| Postgres | 0.96 | 1.02 | 1.02 | 1.01 | 1.33 |

- **Largest ratios** (≤ 0.1 s / (0.1, 1]): CorrBound-d 2.76x / 1.45x, LpBound 8.01x / 3.25x, Postgres
  21.0x / 22.7x.
- TrueCard's run-to-run coefficient of variation on our shared host has a median of 6.6% (90th
  percentile 27%), so single queries are noisy. The bucket medians are the robust part. They show the
  paper's picture: all three estimators are close to TrueCard in most buckets, and Postgres' own
  estimates are the slowest for the > 100 s query (1.40x vs. 1.33x in the shipped files).
- Sums of the per-query means: TrueCard 459.9 s, CorrBound-d 449.8 s, LpBound 447.0 s, Postgres
  579.5 s.

### Table 3 (JOBlight-Q68)

Mean of 3 executions of `SELECT COUNT(*)` (client wall clock); paper values in parentheses:

| estimator | paral. | join order (paper) | join operators (paper) | time s (paper) |
|---|---|---|---|---|
| TrueCard | off | mk,t,ci,mi,mc (same) | NL, NL, NL, NL (same) | 0.309 (0.186) |
| CorrBound-d | off | mk,t,ci,mi,mc (same) | NL, NL, NL, HASH(mk,t,ci,mi) (same) | 0.601 (0.409) |
| LpBound | off | mk,t,**mi,ci**,mc (mk,t,ci,mi,mc) | NL, NL, NL, HASH(mc) (same) | 1.150 (0.759) |
| Postgres | off | mk,mc,t,mi,ci (same) | NL, NL, NL, NL (same) | 6.690 (4.291) |
| TrueCard | on | mk,t,ci,mi,mc (same) | NL, NL, NL, NL (same) | 0.297 (0.194) |
| CorrBound-d | on | mk,t,ci,mi,mc (same) | NL, NL, NL, pHASH(mk,t,ci,mi) (same) | 0.297 (0.459) |
| LpBound | on | **t,mk,mi,ci**,mc (mk,t,ci,mi,mc) | **pMERGE, pNL, pNL**, pHASH(mc) (NL, NL, NL, pHASH(mc)) | 0.717 (0.675) |
| Postgres | on | mk,mc,t,mi,ci (same) | NL, NL, NL, NL (same) | 4.868 (4.268) |

- Six of the eight plans are identical to the paper's, including both CorrBound-d rows. LpBound
  differs: PostgreSQL 18 joins `mi` before `ci` and, with parallelism on, parallelizes the lower joins.
- The ranking TrueCard < CorrBound-d < LpBound < Postgres holds with parallelism off. With parallelism
  on, CorrBound-d equals TrueCard (0.297 s each) and stays ahead of LpBound and Postgres.
- A `--quick` run gave the same eight plans.

## 8. Fig 2 and Fig 3

**Fig 2 (SM).**
- **Statistics.** They were regenerated from `data/datasets/dblp/*.csv` and match the authors' files:
  - the LpBound statistics pickle is value-identical (15,438 values; same size, 334,918 B);
  - the 225 × 317,080 degree-vector matrix has 0 differing entries;
  - the correlation norms agree to 2.6e-14 relative.
- **CorrBound-e.** The inter- and intra-relation constraints are solved with GLOP: 400/400 queries
  within 1e-9, max |Δlog2| 5.0e-13, median error 6.23.
- **LpBound.** The paper used the LpFlow flow bound (`--mode lpbound`, default `--solver flow`):
  400/400 within 1e-9, max |Δlog2| 2.4e-10, median 65.35.
  - The full polymatroid LP with GLOP (`--solver glop`) is shipped as an extra and is not the
    paper's setting. It gives median 65.58 and differs on 54/400 queries.
- **Metric.** Fig 2 plots estimate / true. Groups are the number of edge relations (11–28); outliers
  are hidden.

**Fig 3 (pre-filtered STATS).**
- **Configuration.** In the paper's pre-filtered setting, CorrBound-s is CorrBound with
  `uci_sketch_enabled=True, uci_sketch_num_tables=3, uci_sketch_bin_number=<bins>`, and correlation
  norms off.
- **What enters the LP.** For every connected 2- and 3-relation subquery whose relations share one
  join-variable class, a join size is added to the LP as an inner-product constraint. It comes from a
  5 x `<bins>` count sketch built on the **filtered** relations; non-positive values are skipped.
- **Where these values come from.** They were computed with UCISketch's code and are shipped in
  `output/uci_sketches_precomputed/stats_sub_bin_<bins>_medians_5.csv`. UCISketch's own Fig 3 values
  are its full-query estimates in `stats_bin_<bins>_medians_5.csv`.
- **What we recompute.** Only the LP is recomputed, and it is deterministic: max |Δlog2| 8.5e-14 /
  7.1e-15 / 1.1e-14 / 7.1e-15 for 1k / 10k / 100k / 1M bins.
- **JOBlight.** The same path also runs for JOBlight, which the paper did not plot. At 5x10k it
  matches the authors' result in their working repository (not in `results/paper/`) to 3.6e-15.
- **Plotting.** `make_figures.py` uses max(1, ·), so UCISketch's negative estimates are drawn at 1.

## 9. Optimized path: parity

`.venv/bin/python -m corrbound.native.parity_check` runs the Python path and the native path on the same
database and pickles, for all queries, with the default tensor configuration (2026-09-24 14:21):

| check | STATS R=15k (146 q) | JOBlight R=250k (70 q) |
|---|---|---|
| statistics dict identical (exact float equality) | 146/146 | 70/70 |
| predicate ids (MCV id / histogram bucket) identical | 146/146 | 70/70 |
| 3- to 5-way values bit-identical (relation subsets) | 902/902 | 339/339 |
| 3- to 5-way inner products evaluated, native (Python) | 11,021 (11,854) | 1,714 (1,720) |
| 2-way values, max relative difference to the Python float32 dots | 1.8e-6 | 5.5e-7 |
| 2-way values vs. the Python candidates evaluated in float64 | 1.1e-15 | 9.1e-16 |
| final estimate within 1e-9 (log2-relative) | 117/146 | 43/70 |
| remaining estimates explained by the 2-way rounding | 29/29 | 27/27 |
| max relative difference of the estimate | 9.8e-8 | 1.3e-7 |

- **Why 2-way values differ.** The Python path computes a 2-way value as `np.dot` of two float32 SVD
  rows, i.e. a float32 BLAS `sdot`. Its last bits depend on the CPU's BLAS kernel (OpenBLAS picks
  the kernel at run time). The native code
  accumulates the same float32 values in float64.
- **Proof that this is the only difference.** For every query that differs, `parity_check.py`
  re-solves the LP with the native statistics and the Python 2-way values. It gets the Python
  estimate within 1e-9.
- **Inner products.** The native code merges candidate combinations that resolve to the same rows, so
  it evaluates slightly fewer products than the Python path; every relation subset gets the same value.
- **Correlation norms.** In the optimized path they come from `CorrNormIndex`, an in-memory copy of
  the `corr_norms` table. It equals the DuckDB fetch on 146/146 and 70/70 queries.
- **Estimates vs. the accuracy run.** The native estimates equal
  `results/reproduced/accuracy_acyclic/<bench>/corrbound_d_<bench>_R<R>.csv` to 1.3e-7 relative (0 queries
  above 1e-6).

## 10. Environment differences

- **DuckDB 1.3.2 instead of 0.10.1.**
  - The LpBound estimates on all 216 acyclic queries are identical to the paper's (max |Δlog2|
    2.8e-14).
  - Databases created by DuckDB 1.x (storage version ≥ v1.0.0) open with 1.3.2.
  - The tensor pickles are built from the MCV and histogram tables of this database (§2).
- **LP solvers.** The estimates come from OR-Tools GLOP (the Python path, as in the authors' code);
  the timings from HiGHS 1.7.2 (C++). Every exported LP gives the same optimum in both, to 1e-9 in
  log2, or within the solvers' ~1e-7 feasibility tolerance.
- **Python and NumPy.** Python 3.11; NumPy 1.26.4 with OpenBLAS `DYNAMIC_ARCH` (see §9 for the
  float32 consequence).
- **Hash-seed order.** `PYTHONHASHSEED` affects the LP construction order. It causes last-bit
  differences in 1–2 STATS estimates (3.6e-15 in log2). `reproduce.sh` sets `PYTHONHASHSEED=0`.
- **Docker.** The images were validated statically, as described in `docs/DOCKER.md`; they were not
  built on our host (no access to the Docker daemon). The C/C++ parts are
  compiled with `-march=native` inside the image, so the image must be built on the machine that
  runs it.
- **Shared host.** Other users' jobs kept the load at 1–45 on 48 hardware threads. It affects every
  timing (GIP, precompute, PostgreSQL). It does not affect the estimates, which are deterministic
  (CorrBound-s with a fixed seed).

## 11. Code changes made while packaging

Changes to the original repository code made while packaging (command-line interfaces, paths,
configuration). Algorithms are unchanged except where noted.

- **Estimates (§2).**
  - `tensor/db_stats.py`: inclusive histogram lower bound (`>=`, changed from `>`), as in the norms.
  - `tensor/tensor.py`: the candidate rule of the generalized inner products is selectable
    (`variant`); the default is the paper's configuration `all` (§2).
  - `tensor/data_preparation_svd.py`: per-join-variable SVD ranks (the paper's), an exact Gram matrix
    with a dense eigendecomposition (identical rows merged first), a fixed ARPACK `random_state`, the
    2-way degree vectors taken from the k-way extraction, and explicit paths.
- **Precompute speed.** `tensor/data_preparation.py`: `tensor_decomp_greedy_fast`, the same arithmetic
  as the original decomposition, reading each matrix once, relations in parallel threads (byte-identical
  pickles).
- **Cyclic queries.**
  - `cyclic/LPBuilder.py`:
    - `inter_relation_constraints` / `intra_relation_constraints` flags, so that LpBound = both off;
    - a cached loader of the SM artifacts from `output/sm/`;
    - the unused `X_B` lookup removed;
    - CSR degree-vector rows densified before `np.power` (elementwise power).
  - `LpFlow/flow_bound.cpp`: logs to `./log.txt` only if `CORRBOUND_FLOW_LOG` is set.
- **Imports.**
  - `acyclic/corrbound.py`: lazy import of the sketch module, so torch is only needed for CorrBound-s.
  - `tensor/two_way_approx.py`: the module-level db module is chosen from `BENCHMARK` (default STATS).
  - `preprocessing/config.py` and `degree_vector_builder.py`: import paths.
  - `cyclic/utility.py`: import path.
- **Sketches.**
  - `uci_sketches/fetch_uci_sketch_estimates.py` falls back to the shipped
    `benchmarks/workloads/<b>/<b>_subqueries.csv` (same order, verified).
  - `sketches/hash_functions.py` raises a clear error when kwisehash is missing.
- **Timing.**
  - `solver/berge_lp_solver.py`: a 6-line hook to export the solved LP (`solver/lp_export.py`).
  - `tensor/gip_timing.py`: kernel-only GIP timing with the native kernels, used by the accuracy
    experiment; `benchmarks/experiments/accuracy_acyclic.py`: a NumPy batch kernel for the CorrBound-s GIP.
  - `cpp_solver/corrbound_parallel/` was rewritten as a port of the authors' newer runner (the
    format is in `docs/LP_JSON_FORMAT.md`).
- **PostgreSQL.**
  - `data/sql_scripts/postgres/imdb/imdb_create.sql` and `stats/stats_load.sql`: directory
    placeholders.
  - New `load_imdb.sh`; `benchmarks/experiments/utils/postgres_utils.py` was extended.
- **Experiment drivers.** `benchmarks/experiments/*.py` were rewritten as argparse CLIs around the
  original logic.
- **New code.**
  - `src/corrbound/native/`, the optimized pipeline;
  - `cyclic/sm_precompute.py`;
  - everything in `scripts/`.

## 12. Notes on the code

- `src/corrbound/acyclic/corrbound.py` still wraps the sketch imports in a bare `try/except` that
  prints "No mode selected" and exits with status 0. It is triggered with `CORRBOUND_MODE=sketches`
  when torch or kwisehash is missing. The scripts check these imports first and print an install
  hint instead.
- `src/corrbound/solver/statistics_inequalities.py:134` can emit
  `RuntimeWarning: invalid value encountered in log2`. It is emitted for a negative sketch or SVD
  inner product of a subquery (possible with Fast-AMS sketches); the value is passed to the LP
  unchanged, and the estimates contain no NaN.
- The statistics build rewrites the tracked files `output/statistics_sql/*.sql` with a
  hash-seed-dependent column order. `scripts/build_statistics.py` restores them afterwards.
- Some experiment scripts write `--quick` results to the same files as a full run unless
  `--results-dir` is given: `accuracy_acyclic_tensor` and `run_cyclic.py`. `reproduce.sh --quick`
  always uses `results/quick/`. `run_estimation_paper.py`, `run_lp_timing.py`,
  `run_estimation_optimized.py` (also with `--queries`), `build_tensors.py` and `build_statistics.py`
  default to `results/quick/` under `--quick`; the first three refuse to overwrite full-run entries.
- `reproduce.sh --tensor-dir DIR` (other than `output/tensor_objs`) leaves the native parity step out:
  `corrbound.native.parity_check` reads the pickles of the Python path from `output/tensor_objs/`.
- `src/corrbound/preprocessing/` (`DegreeVectorBuilder`) is legacy and does not run with the current
  modules; `scripts/build_tensors.py` replaces it.
- Legacy code in `src/corrbound/cpp_solver/` (the top-level `CMakeLists.txt`, `compile.sh`, `src/*`)
  is not built; see `docs/LP_JSON_FORMAT.md` §8.
- `data/download_imdb_data.sh`, `data/create_*_benchmark.sh`,
  `benchmarks/experiments/space_requirements.py` and `statistics_computation_time.py` are legacy
  and not used; `scripts/setup_data.sh` replaces the first one and downloads IMDB from
  <https://event.cwi.nl/da/job/imdb.tgz>.
- The accuracy experiment builds a native tensor blob for every rank it times (all 14 ranks: 2.8 GB
  under `output/native/`).
