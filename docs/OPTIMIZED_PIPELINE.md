# Optimized (native) CorrBound pipeline

The estimates are computed with the **Python implementation** ("Python path"). This package also
ships a **native C implementation of
the steps before the LP** – SQL parsing, statistics/MCV/histogram lookup and the generalized
inner products (GIP) of degree vectors – ported from the authors' unpublished follow-up prototype
(where it supported one benchmark only) and generalized to the paper's benchmarks, **STATS** and **JOBlight**. It
produces the same statistics and inner products as the Python path (verified on all
146 STATS and all 70 JOBlight queries, see [Parity](#parity)), so it reproduces the same
estimates, only faster.

The per-query timing of the optimized path, including the C++ HiGHS LP time, is produced by
`scripts/run_estimation_optimized.py`, and `scripts/make_table_optimized.py` puts it next to the
paper's Table 1 and this package's Table 1 in `tables/table_optimized_vs_paper.tex`. See
[Optimized path: per-query timing](#optimized-path-per-query-timing) for the commands and results.

## Per-query pipeline: native vs. Python

| step | Python path | optimized path |
|---|---|---|
| SQL -> join graph | `sqlparse` (`acyclic/join_graph/sql_parser.py`) | **native** `cparse.c` |
| predicate ids (MCV id / histogram bucket) | DuckDB point queries on `*_mcv`, `*_histogram` | **native** `statidx.c` over `stat_index.bin` |
| candidate degree-vector rows per join column (every predicate of the relation + the unconstrained row; default tensor configuration `all`) | `CompressedTensor` (`tensor/tensor.py`) | **native** `native_tensor.c` (candidate lists from the resolved predicate ids) |
| l_p-norm statistics (predicate MIN-agg, domain sizes, base norms) | 40–65 DuckDB queries on `norms` | **native** `native.c` + `statidx.c` |
| 2-way inner products (SVD embeddings), min over candidate pairs | `np.dot` of float32 rows | **native** `tensor_ip.c` (float64 accumulation; AVX2, 4 accumulators) |
| 3/4/5-way generalized inner products, min over candidate combinations | scipy/numpy integer products | **native** `tensor_ip_full_cand` in `tensor_ip.c` + `ckernel.c` (AVX2 + OpenMP, round-up FP) |
| intra-relation correlation norms (`join_corr_norms_enabled`) | DuckDB queries on `corr_norms` | in-memory index `corr_index.py` (Python dicts built once from `corr_norms`; identical values), using the natively resolved predicate ids |
| LP (Berge) build + solve | OR-Tools GLOP (accuracy) / C++ HiGHS (timing) | timing: the same C++ HiGHS runner on the same LPs; `NativeEstimator.estimate` uses the Python `run_solver` (GLOP) for the estimate |

Parse + statistics + GIP run in **one C call** (`nt_fetch` in `libcorrnative.so`) with no
Python in the loop; each of the three phases is timed inside C with `CLOCK_MONOTONIC`.

The correlation norms are only needed for relations with two join columns in a query
(STATS: `posts`, `comments`, `votes`, `postHistory`, `postLinks`; JOBlight has none). In the
Python path they are a handful of DuckDB lookups (first `parity_check.py` run: **6.5 ms/query mean,
16 µs median** on STATS; most queries issue none). The optimized path reads the whole
`corr_norms` table once (STATS: 21,932 rows, ~0.6 s) into `CorrNormIndex`
(`src/corrbound/native/corr_index.py`), which evaluates exactly the WHERE/OR conditions and the
NULL-ignoring column-wise MIN of `fetch_corr_norms`; `run_estimation_optimized.py` checks on
every query that the result equals the DuckDB fetch (146/146 STATS, 70/70 JOBlight). The index
still needs the Python `JoinGraph` (its parse is not counted, like the LP construction that
the C++ LP timing also excludes).

## Files (`src/corrbound/native/`)

| file | role | changes from the prototype |
|---|---|---|
| `cparse.c/.h` | native SQL parser (FROM/WHERE conjunctions, transitive join pools, PK-FK annotation, inequality merging); schema read from the blob | DATE literal encoding changed, parse buffer reused |
| `statidx.c/.h` | mmap reader/resolver of `stat_index.bin` (MCV ids, range ids, most-selective, MIN-agg norms, base norms) | – |
| `native.c/.h` | orchestration = C twin of `corrbound.acyclic.stat_fetcher.main._fetch_statistics` | **rewritten**: reproduces CorrBound's shipped fetcher and fails where Python would raise |
| `tensor_ip.c/.h` | tensor blob reader, member resolution, subquery enumeration, candidate lists (duplicates merged, cross product, min per relation subset), 2-way dots, k>=3 dispatch | per-side 2-way embedding, key may be absent from one pickle, exact scratch sizing, candidates (`tensor_ip_full_cand`) |
| `ckernel.c` | k-way kernels (fused dense alpha, leader-probe sparse), FE_UPWARD | sparse batch scheduled per query, dense column chunk chosen per call |
| `native_tensor.c/.h` | single-call entry `nt_load/nt_fetch/nt_free` (parse once, 3 timers, ids output) | rewritten API |
| `build.sh` | builds `libcorrnative.so` | new |
| `blob_format.py`, `export_blob.py` | stat blob contract + exporter (DuckDB -> `stat_index.bin`) + `load_blob` | generalized (any schema, dates, case-insensitive table bases, invariant checks) |
| `stat_index.py` | Python reference `StatIndex` + `fetch_statistics_native_main` (twin of `_fetch_statistics`) | trimmed to the CorrBound twin, date handling added |
| `tensor_blob.py`, `export_tensor_blob.py`, `kway_dataset.py` | tensor blob contract + exporter (pickles -> `tensor_<R>.bin`) | generalized by benchmark; `kway_dataset.py` = `build_p3_dataset` extracted from `apq_ip_timing.py`/`harness.py` |
| `export_blobs.py` | CLI: build both blobs of a benchmark | new |
| `__init__.py` | `NativeEstimator` (ctypes) | adapted from `NativeFetcher` / `NT` wrappers |
| `parity_check.py` | parity + per-query timing vs. the Python path | new |
| `corr_index.py` | `CorrNormIndex`: in-memory `corr_norms` lookup, drop-in for `fetch_corr_norms` | new (phase 2) |
| `scripts/run_estimation_optimized.py` | per-query timing of the optimized path (+ C++ LP; also the Python implementation's wall time), single-query CLI | new (phase 2) |
| `scripts/make_table_optimized.py` | `tables/table_optimized_vs_paper.tex` from the summaries | new (phase 2) |

## Build

```bash
bash src/corrbound/native/build.sh        # -> src/corrbound/native/libcorrnative.so (~180 KB, ~5 s)
```

`/usr/bin/gcc` is used unless `CORRBOUND_CC` is set (the generic `$CC` is ignored on purpose:
conda sets it to its own compiler). Flags: parser/stat parts
`-O3 -march=native -funroll-loops -fPIC` **without** `-frounding-math` (bit parity with the
float64 DuckDB/Python path); kernels `tensor_ip.c`, `ckernel.c` additionally
`-fopenmp -mno-avx512f -fno-tree-vectorize -frounding-math -DUSE_OMP`. Needs x86-64 with **AVX2**
(the kernels use 256-bit intrinsics); `build.sh` checks this and exits with code 3 otherwise.
`CORRBOUND_MARCH=-march=x86-64-v3` gives a portable build (verified to compile; not benchmarked).
Links only libm, libgomp, libc. The kernels are compiled with `-Wno-misleading-indentation`
(the generic kernel variants in `ckernel.c` that this pipeline does not use would warn otherwise),
so the build prints no warnings.

## Blobs

```bash
.venv/bin/python -m corrbound.native.export_blobs --benchmark stats    [--R 15000]  [--verify]
.venv/bin/python -m corrbound.native.export_blobs --benchmark joblight [--R 250000] [--verify]
```

Inputs: `benchmarks/schemas/<bench>_schema.json`, the DuckDB statistics DB
`data/duckdb/<bench>_duckdb.db` (tables `norms`, `*_mcv`, `*_histogram` built by the paper
statistics pipeline), and `output/tensor_objs/dict_vectors_k_way_join_<bench>_<R>.pkl` +
`dict_vectors_two_way_join_<bench>.pkl`. Outputs in `output/native/<bench>/`:
`stat_index.bin`, `tensor_<R>.bin` and a report with sizes, times and warnings: `export_all_<R>.json`,
or `export_stat_<R>.json` / `export_tensor_<R>.json` when only one part is exported (`--only stat|tensor`,
as `run_estimation_optimized.py` does when one input changed).
**Re-export whenever the DuckDB statistics or the pickles change** (the blobs are a copy).
`--tensor-dir DIR` reads the pickles from another directory. `scripts/run_estimation_optimized.py`
does this automatically: it records the inputs (path, size, mtime) of each blob in
`output/native/<bench>/{stat_index,tensor_<R>}.source.json` and re-exports a blob when they
change or when the blob is missing.

Measured (this machine, project venv, DuckDB 1.3.2, the regenerated pickles of `scripts/build_tensors.py`):

| benchmark | stat_index.bin | export | tensor blob | export (+ pickle load) | `--verify` |
|---|---|---|---|---|---|
| STATS (R=15000) | 6.49 MB, 49,593 norm rows, 13 blocks, 12 MCV + 17 histogram tables | 1.0–1.6 s | `tensor_15000.bin` 103.3 MB (D=15000, 9,391 rows, 7.24 M nnz) | 1.4 s (+0.1 s) | round trip PASS, 0.6 s |
| JOBlight (R=250000) | 1.84 MB, 13,031 norm rows, 6 blocks, 8 MCV + 1 histogram tables | 0.9–1.0 s | `tensor_250000.bin` 169.8 MB (D=250000, 10,568 rows, 15.9 M nnz) | 2.1 s (+0.1 s) | round trip PASS, 0.8 s |

The tensor blob is larger than the pickles because counts and column indices are stored as
uint32 (the STATS/JOBlight pickles use uint16 counts) and the float32 2-way embeddings are
copied. The blobs are mmap'd: loading takes ~10 ms.

Encodings worth knowing:
- **Dates.** The Python parser stores a date literal as its *local-time* epoch
  (`datetime.strptime(...).timestamp()`) and DuckDB compares the histogram `TIMESTAMP`
  bounds with `to_timestamp(epoch)::TIMESTAMP`, i.e. with the literal's wall-clock time in
  the session time zone. The blob stores TIMESTAMP/DATE bounds (and MCV values) as
  wall-clock epoch seconds (the TIMESTAMP read as UTC) and `cparse.c` encodes date literals
  with `timegm` – time-zone independent and identical to the Python path except for literals
  inside a DST gap of the session time zone (none in the workloads; all 146 STATS range ids
  matched).
- **Strings.** String MCV values are supported (`mcv_str` section); string range predicates
  are rejected (none in STATS/JOBlight).
- **uint16 pickles** are widened to uint32; D = the widest k-way matrix. Counts must be
  < 2^31 (the AVX kernel converts via signed int32; checked at export; STATS/JOBlight
  counts fit in uint16).
- Catalog invariants checked at export (warnings in the JSON): no NOPRED rows with a PK-FK
  relation, unique NOPRED `pred_value_id` per block, no NULL `pred_value_id`/`l1`. All hold
  for STATS and JOBlight.

## Python API

```python
from corrbound.native import NativeEstimator
ne = NativeEstimator("stats", R=15000).load()         # blobs from output/native/stats/
statistics, dot_stats, t = ne.fetch(sql)
#   statistics : {(alias, col): [l0, l1, l2^(1/2) .. l10^(1/10), l_inf]}  == fetch_statistics_for_query
#   dot_stats  : [(pool_id, [aliases], estimate)]  (native pool numbering)
#   t          : {"parse_us", "fetch_us", "gip_us"}
estimate, t = ne.estimate(sql)   # + py_parse_us, corr_us, lp_us
```

`estimate` parses the query once more with the Python parser (the Berge LP builder needs the
Python `JoinGraph`; not part of the native timings), remaps the native pool ids to the Python
ones via `(alias, column)`, copies the native predicate ids onto the join graph, fetches the
correlation norms with the Python DuckDB fetcher and calls
`corrbound.solver.main.run_solver(jg, statistics, dot_stats, corr_norms, method="berge")`.
`use_tensor=False` gives a statistics-only (LpBound) native path. `threads=` sets the
OpenMP threads of the k-way kernels (default: `OMP_NUM_THREADS`, else #cpus/2).
`nt_fetch` uses static scratch buffers: one call at a time per process.

## Parity

```bash
.venv/bin/python -m corrbound.native.parity_check --benchmark stats    --threads 8   # 146 queries, ~20 s
.venv/bin/python -m corrbound.native.parity_check --benchmark joblight --threads 8   # 70 queries, ~6 s
```

For every query it runs the Python path (`parse_sql_query_to_join_graph` ->
`fetch_statistics_for_query` -> `CompressedTensor.fetch_tensor_estimates` ->
`fetch_corr_norms` -> `run_solver`) and the native path on the **same** DuckDB DB and
pickles, with the same tensor configuration (default `all`), and writes
`results/reproduced/estimation_time_optimized/<bench>/parity_<bench>_R<R>.json`
(+ `_per_query.csv`). The reports of the run below (2026-09-24 14:21, the pickles of
`scripts/build_tensors.py` in `output/tensor_objs/`) are shipped in
`results/authors_run_2026-09-24/estimation_time_optimized/<bench>/parity_<bench>_R<R>{.json,_per_query.csv}`.

| check | STATS R=15000 (146 q) | JOBlight R=250000 (70 q) |
|---|---|---|
| statistics dict identical (keys + exact float equality) | **146/146** | **70/70** |
| predicate ids (mcv_id / range_id) identical | **146/146** | **70/70** |
| Python reference `StatIndex` from the blob == DuckDB fetcher | 146/146 | 70/70 |
| k>=3 values bit-identical (one per relation subset) | **902/902** (146/146 queries) | **339/339** (70/70) |
| k>=3 inner products evaluated: native (Python) | 11,021 (11,854) | 1,714 (1,720) |
| 2-way values, max `\|py-nat\|/max(\|py\|,\|nat\|,1)` vs. the float32 NumPy dots | 930 values, **1.8e-6** | 357 values, **5.5e-7** |
| 2-way values vs. the Python candidates evaluated in float64 | **1.1e-15** | **9.1e-16** |
| final estimate within 1e-9 relative in log2 space | 117/146 | 43/70 |
| remaining estimates: explained by the 2-way float32 rounding | 29/29 | 27/27 |
| max relative difference of the final estimate | 9.8e-8 (log2-rel 7.6e-9) | 1.3e-7 (log2-rel 1.6e-8) |
| errors (either path) | 0 | 0 |

The native code merges candidate combinations that resolve to the same degree-vector rows, so it
evaluates slightly fewer k>=3 products than the Python path; every relation subset gets the same value.

**Why not all estimates are within 1e-9.** The Python path's 2-way inner product is
`np.dot` of two float32 SVD rows, i.e. a float32 BLAS `sdot` whose result depends on the
BLAS kernel (project venv: numpy 1.26.4 with OpenBLAS 0.3.23, `DYNAMIC_ARCH`, i.e. the kernel
is picked per CPU at run time).
The native path accumulates the same float32 values in float64; `parity_check.py` compares each native
2-way value with the Python path's own candidate vectors evaluated in float64 (tolerance 1e-9,
`--tol-2way-f64`) and reports the float32 difference separately. Whenever such a 2-way constraint is
binding in the LP the estimates differ by <= 1.3e-7 relative. `parity_check.py` proves that this is the
*only* source: for each such query it re-solves the LP with the native statistics and native k>=3
values but the Python 2-way values and gets the Python estimate within 1e-9 (29/29 STATS, 27/27
JOBlight). The 2-way tolerance is absolute below 1 (near-zero SVD dots).

## Optimized path: per-query timing

This section measures the optimized path, including the C++ HiGHS LP time for all subqueries of
a query. The same run also records the wall time of the Python implementation including Python
overhead (`paper_path_measured` in `summary.json`), on the same machine and data.

### Commands (repo root)

```bash
# prerequisites: .venv, data/duckdb/<bench>_duckdb.db with statistics tables,
#   output/tensor_objs/ pickles (scripts/build_tensors.py), the C++ runner (scripts/build_cpp.sh),
#   LP JSONs output/lp_json/<bench>/corrbound_d_R<R>/ (scripts/export_lps.py --variant corrbound_d).
# libcorrnative.so and the blobs in output/native/<bench>/ are built automatically if missing/stale.
.venv/bin/python scripts/run_estimation_optimized.py --benchmark joblight --threads 8   # 70 queries, ~21 s
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats    --threads 8   # 146 queries, ~60 s
.venv/bin/python scripts/make_table_optimized.py --check-compile [--markdown]         # -> tables/table_optimized_vs_paper.tex

.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats --quick          # smoke test: first 10 queries, ~4 s
#   (~11 s on the first run, which also builds libcorrnative.so and the blobs)
#   (--quick / --queries write to results/quick/ unless --results-dir is given; a partial run never replaces
#    the summary.json of a run over all queries (--force does), partial runs replace each other; with only
#    the 3-query LP export of --quick (output/lp_json/<bench>/corrbound_d_R<R>_quick/) the summary covers
#    those 3 queries)

# one query: estimate + timing breakdown on stdout, writes no files (2-6 s)
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats \
    --sql "SELECT COUNT(*) FROM badges as b, users as u, posts as p WHERE b.UserId = u.Id AND p.OwnerUserId = u.Id AND u.UpVotes>=10 AND p.Score>=5;"
```

The script sets `CORRBOUND_MODE=tensor`, `BENCHMARK`, `OPENBLAS_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=--threads` itself. Other options: `--R`,
`--n-best` (5), `--py-reps` (3; 0 skips the Python path), `--queries 1-20,33`, `--no-lp`,
`--lp-json-dir`, `--lp-runs` (10), `--lp-invocations` (3), `--lp-wait-min`, `--tensor-dir`,
`--results-dir` (default `results/reproduced`; `results/quick` with `--quick`/`--queries`), `--force`.
`--threads auto` (the default; `reproduce.sh` passes min(8, nproc/2), or its `--threads`) uses half of the
currently idle hardware threads, capped at 24; the results below used `--threads 8`. If the LP
JSONs are missing, the LP and total columns are written as `nan` and `summary.json` says
`"lp": {"status": "pending"}`. `--sql` also prints the Python-path breakdown and, for a
workload query, its C++ LP time from the last benchmark run (it looks in `--results-dir`,
`results/reproduced` and `results/quick`, and says which file it used). Its LP line is the Python GLOP
solve of the full query only.

### What is measured

For each query, in three passes, so that the native loop is not interleaved with DuckDB/Python
work (see *Threads*):

1. **native**: one warm-up `nt_fetch` call, then 5 calls back to back. Per phase, the minimum
   of the C timers `parse_us`, `fetch_us`, `gip_us` is kept, plus the best whole call
   (`native_total_us`) and the ctypes call time seen from Python (`native_call_us`).
2. **native estimate + corr norms**: the estimate (native statistics and GIP; Python
   JoinGraph; Berge LP with GLOP) and the correlation-norm lookup, best of 5:
   `CorrNormIndex` (`corr_us`, used by the optimized path) and the DuckDB `fetch_corr_norms`
   (`corr_duckdb_us`). The two results are compared on every query.
3. **Python implementation** (wall time including Python overhead, `paper_path_measured`), best of 3
   per step, with a fresh JoinGraph per repetition: `sqlparse` parse,
   `fetch_statistics_for_query` (DuckDB), `CompressedTensor.fetch_tensor_estimates` (GIP =
   its `dot_product_estimation_time` timer, first call; the wall time is kept as
   `py_gip_us`), and `fetch_corr_norms` (DuckDB).
4. **LP**: `corrbound_parallel --parallel --warmup-pass`, with `--threads` OpenMP threads, on
   the exported LPs of all connected subqueries of each query (JOBlight 696, STATS 2,577).
   Per query: the median over 10 runs within an invocation, then the minimum over 3
   invocations. This removes load bursts that hit all consecutive runs of one query. The LPs
   are exported from the Python path and are identical for the optimized path up to the 2-way
   rounding, so both rows use the same LP time.

Totals per query: optimized = best `nt_fetch` call + corr + LP; Python path = parse + fetch +
GIP + corr + LP. Means and medians are taken over queries.

Outputs in `results/reproduced/estimation_time_optimized/<bench>/`:
- `per_query.csv`: QueryID, parse_us, fetch_us, gip_us, corr_us, lp_ms_parallel,
  estimate_native, estimate_paper, rel_diff, total_ms, native_total_us, native_call_us,
  corr_duckdb_us, corr_index_equal, n_dots, n_corr, estimate_python, rel_diff_python,
  py_parse_us, py_fetch_us, py_gip_us, py_gip_paper_metric_us, py_corr_us, py_glop_lp_us,
  py_total_ms, glop_lp_us_native, py_parse_for_lp_us (the Python JoinGraph parse that the corr-norm
  lookup and the LP construction need; not in `total_ms`), n_ip_2way, n_ip_kway, n_ip_python,
  n_candidates (inner products and candidates of the query).
  - `estimate_paper` is read from `<results-dir>/accuracy_acyclic/<bench>/corrbound_d_<bench>_R<R>.csv`,
    else `results/reproduced/`, else `results/paper/` (the paper's Fig 1 file).
  - `estimate_python` is the Python path computed in the same run.
  - With LP JSONs for only some queries, `summary.json` covers those queries in every column
    (`n_queries`; `n_queries_measured` counts all), so the columns add up.
- `summary.json`: the tensor configuration (`tensor_variant`), the inner-product counts, means, medians
  and min/max per step for the optimized path (`optimized_native`) and for the Python implementation's
  wall time including Python overhead (`paper_path_measured`), the LP
  status and settings, threads, the load average before, after each pass and after the LP,
  `peak_load1` / `saturated`, the blob provenance, the paper's Table 1 values, and the
  estimate agreement.
- `lp_corrbound_d_<bench>_parallel.csv`: the raw runner rows (query_id, run_id,
  total_time_ns). run_id continues across the 3 invocations.
- `parity_<bench>_R<R>.json` + `_per_query.csv`: the parity report (see [Parity](#parity)).

### Results (2026-09-24 14:21, `--threads 8`, 1-min load average 1.4–1.7)

Mean over all queries, ms. The Markdown twin of `tables/table_optimized_vs_paper.tex`
(`make_table_optimized.py --markdown`). "Paper, Table 1" = the values printed in the paper;
"Reproduced, Table 1 method" = the GIP and LP cells of this package's Table 1; Speedup = GIP+LP of
that row divided by the optimized path's GIP+LP and total:

|---|---|---|---|---|---|---|---|---|
| JOBlight | Paper, Table 1 | -- | -- | -- | 8.48 | 0.74 | 9.22 | -- |
|  | Reproduced, Table 1 method | -- | -- | -- | 0.54 | 0.29 | 0.82 | -- |
|  | Optimized native path | 0.0074 | 0.0080 | 0.0014 | 0.55 | 0.32 | 0.87 | 0.89 |
|  | Speedup vs. paper |  |  |  |  |  | 11x | 10x |
|  | Speedup vs. reproduced |  |  |  |  |  | 0.9x | 0.9x |
| STATS | Paper, Table 1 | -- | -- | -- | 3.57 | 0.96 | 4.53 | -- |
|  | Reproduced, Table 1 method | -- | -- | -- | 0.14 | 0.49 | 0.63 | -- |
|  | Optimized native path | 0.010 | 0.012 | 0.048 | 0.14 | 0.72 | 0.86 | 0.94 |
|  | Speedup vs. paper |  |  |  |  |  | 5.2x | 4.8x |
|  | Speedup vs. reproduced |  |  |  |  |  | 0.7x | 0.7x |

- **The paper reports the slower pipeline; the optimized native pipeline is faster and gives the same
  estimates**: 0.89 / 0.94 ms per query for parse, fetch, corr, GIP and LP, against the paper's Table 1
  GIP + LP of 9.22 / 4.53 ms.
- **Medians** (ms, optimized path): JOBlight total **0.73**, GIP 0.45, LP 0.26. STATS total **0.49**,
  GIP 0.071, LP 0.35.
- **GIP.** The optimized path's GIP is the time of the same native C kernels that this package's
  Table 1 (`tables/table1_estimation_time.tex`, `docs/ESTIMATION_TIME.md`) times as kernel time
  (0.54 / 0.14 ms there, 0.55 / 0.14 ms here). `paper_path_measured.gip_ms` in `summary.json` is the
  Python implementation's own timer (`dot_product_estimation_time`, first call per query), i.e. wall
  time including Python overhead.
- **Estimates.** Native vs. the Python path in the same run: max relative difference
  **1.3e-7** (JOBlight) and **9.8e-8** (STATS). Native vs.
  `results/reproduced/accuracy_acyclic/*/corrbound_d_*.csv` gives the same maxima; 0 queries
  differ by more than 1e-6. The only cause is the 2-way float32 rounding (see Parity).
- **Correlation norms.** `CorrNormIndex` equals the DuckDB fetch on 70/70 and 146/146 queries.
  STATS mean: 0.048 ms, against 3.2 ms for the DuckDB fetch in the same pass. Most queries
  need no correlation norms; the median is 2 µs for both.
- **Where the time goes.** In the optimized path, parse, fetch and corr take microseconds; the LP
  dominates on STATS (0.72 of 0.94 ms) and the GIP on JOBlight (0.55 of 0.89 ms).
- **The optimized total is a sum of separately timed parts**, not the cost of one estimate call. It
  excludes the Python JoinGraph parse (sqlparse, 3.1 / 4.4 ms per query on JOBlight / STATS;
  `py_parse_for_lp_us`), which the corr-norm lookup and the LP construction need, and the LP
  construction itself (the timed LPs are the JSON exports of the Python path). A warm
  `NativeEstimator.estimate()` call on the README's `--sql` query takes 7–9 ms (sqlparse parse ~3.5 ms,
  GLOP LP ~2 ms); the first call ~0.4 s.
- **LP.** The LP means here are 0.32 and 0.72 ms (8 threads). The Table 1 LP timing
  (`scripts/run_lp_timing.py`, written to `results/reproduced/estimation_time/`) ran on the same LP JSONs
  with 24 threads and `OMP_WAIT_POLICY=active`, and got 0.29 and 0.49 ms for CorrBound-d.

### Threads, and the noise caveat

The machine is shared: 48 hardware threads, 1-min load average 1–45 from other jobs
during our measurements (up to ~85 during development of this pipeline). Timings are therefore **noisy**. We use best-of-N per query, medians, the
minimum over LP invocations, and we record the load in every `summary.json`. Treat the
absolute values as indicative.

Oversubscribed OpenMP is the dominant effect. With more OpenMP threads than idle cores, the
native kernels and the LP runner become slower by one to two orders of magnitude. Idle gaps
between calls make it worse: sleeping worker threads must then be woken up.

| measured (this machine, an earlier kernel build; illustrates oversubscription) | 1 | 4 | 8 | 16 | 24 threads |
|---|---|---|---|---|---|
| native GIP, STATS, mean µs, back-to-back best-of-5 (load ~31) | 163 | 142 | 143 | – | 477 |
| same, 20 ms idle before each query | 252 | 156 | 159 | – | 4,200 |
| native GIP, JOBlight, mean µs, 20 ms idle before each query (load ~31) | – | 663 | 400 | 251 | 5,797 |
| C++ LP, STATS (first ~27 queries), mean of per-query median, ms (load 36–42) | – | 0.39 | 0.34 | 1.19 | 14.2 |

When the machine is saturated (1-min load ≥ ~43 of 48), every LP query of the runner took
**~11.8 ms**, whatever the thread count (1, 8 or 24) or wait policy. At 00:38, on 10–30
queries of three different LP directories, it was 11.8 ms. At load 33, three minutes later,
the same command took 0.2 ms. The script therefore warns (`[warn] ... saturated`, and
`"saturated": true` in `summary.json`) when the peak 1-min load reaches 85% of the hardware
threads. Re-run in that case. `--threads auto` picks the thread count from the current idle
capacity. Separately, the script sets `OPENBLAS_NUM_THREADS=1` (found in the first parity runs):
idle-spinning OpenBLAS threads of the Python side otherwise inflate the native GIP to
milliseconds.

## Remaining assumptions / limitations

- **p_max = 10** (12 norm columns l0, l1..l10, l_inf) is compiled in (`statidx.c` rejects
  other blobs, `native.c` rejects other `p_max`); both benchmarks use it.
- **Grammar**: `SELECT ... FROM t [AS] a, ... WHERE` conjunction (`AND`) of equi-joins
  `a.x = b.y` and `a.col OP literal` with OP in `= < <= > >=`; no OR/IN/LIKE/BETWEEN/NULL
  tests (as the Python parser). The SELECT list is ignored.
- Date literals must be `'YYYY-MM-DD HH:MM:SS'` (as in the Python parser); DST-gap literals
  would resolve by wall-clock time (see Encodings). Equality predicates on dates look up
  integer MCV tables (none exist). String range predicates are rejected.
- Degenerate catalog states where the Python fetcher raises (NULL `l0` entering `int()`,
  missing NOPRED rows, `min()` with NULL) make `nt_fetch` return an error instead of a value.
- The k>=3 kernels round toward +inf, so a rounded value is never below the exact one. Results are
  bit-identical to the Python values (integer products + float64 supplement term) **below 2^53** (every
  value of both workloads is, as `parity_check.py` checks); above 2^53 the native value is >= the
  Python value by a few ulps.
- The 2-way dots are float64 reductions of the float32 embeddings (see Parity).
- `tensor_ip.c` assumes all members of a 2-way pair use embeddings of equal rank (true: one
  SVD rank per benchmark) and the 2-way embedding pool < 2^31 floats (asserted at export).
- Relations/join columns not in the tensor pickle are skipped by the enumeration (Python
  would raise); not the case for STATS/JOBlight.
- Single-threaded API: `nt_fetch` uses static scratch (one call at a time per process); the
  k-way kernels themselves use OpenMP.
- Correlation norms (`CorrNormIndex`) and the LP construction are Python; `NativeEstimator.estimate`
  solves the LP with OR-Tools GLOP. The optimized per-query time therefore takes parse/fetch/GIP
  from the native timers, the corr norms from the index lookup, and the LP from the C++ HiGHS
  runner on LPs exported by the Python path (`output/lp_json/`); the LPs are the same up to the
  2-way rounding (see Parity), so their solve times are the same.
- Blobs are derived artefacts (~110 MB STATS / ~172 MB JOBlight at the default ranks; 2.8 GB for all 14
  ranks that the accuracy experiment times) and are not versioned; rebuild them with `export_blobs` after
  (re)building the DuckDB statistics (the scripts do this when the inputs change).
