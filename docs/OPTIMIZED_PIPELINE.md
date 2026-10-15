# Optimized (native) CorrBound pipeline

`reproduce.sh` computes all estimates with the Python implementation ("Python path"). The package
also contains a native C implementation of the steps before the LP (SQL parsing,
statistics/MCV/histogram lookup and the generalized inner products (GIP) of degree vectors) for
STATS and JOBlight, in `src/corrbound/native/`, with the timing script
`scripts/run_estimation_optimized.py`. Neither is used by `reproduce.sh`.

## Per-query pipeline

| step | Python path | native path |
|---|---|---|
| SQL -> join graph | `sqlparse` (`acyclic/join_graph/sql_parser.py`) | `cparse.c` |
| predicate ids (MCV id / histogram bucket) | DuckDB point queries on `*_mcv`, `*_histogram` | `statidx.c` over `stat_index.bin` |
| candidate degree-vector rows per join column | `CompressedTensor` (`tensor/tensor.py`) | `native_tensor.c` |
| l_p-norm statistics | DuckDB queries on `norms` | `native.c` + `statidx.c` |
| 2-way inner products (SVD embeddings) | `np.dot` of float32 rows | `tensor_ip.c` (float64 accumulation; AVX2) |
| 3/4/5-way generalized inner products | scipy/numpy products | `tensor_ip_full_cand` in `tensor_ip.c` + `ckernel.c` (AVX2 + OpenMP, rounding toward +inf) |
| intra-relation correlation norms | DuckDB queries on `corr_norms` | in-memory index `corr_index.py` (built once from `corr_norms`) |
| LP (Berge) build + solve | OR-Tools GLOP (accuracy) / C++ HiGHS (timing) | timing: the same C++ HiGHS runner on the same LP JSONs; `NativeEstimator.estimate` uses GLOP |

Parse, statistics and GIP run in one C call (`nt_fetch` in `libcorrnative.so`); each phase is timed
inside C with `CLOCK_MONOTONIC`.

## Files (`src/corrbound/native/`)

| file | role |
|---|---|
| `cparse.c/.h` | SQL parser (FROM/WHERE conjunctions, transitive join pools, PK-FK annotation, inequality merging) |
| `statidx.c/.h` | mmap reader/resolver of `stat_index.bin` |
| `native.c/.h` | orchestration, C twin of `corrbound.acyclic.stat_fetcher.main._fetch_statistics` |
| `tensor_ip.c/.h` | tensor blob reader, subquery enumeration, candidate lists, 2-way dots, k>=3 dispatch |
| `ckernel.c` | k-way kernels |
| `native_tensor.c/.h` | entry points `nt_load` / `nt_fetch` / `nt_free` |
| `build.sh` | builds `libcorrnative.so` |
| `blob_format.py`, `export_blob.py`, `stat_index.py` | statistics blob format, exporter (DuckDB -> `stat_index.bin`), Python reference reader |
| `tensor_blob.py`, `export_tensor_blob.py`, `kway_dataset.py` | tensor blob format and exporter (pickles -> `tensor_<R>.bin`) |
| `export_blobs.py` | CLI: build both blobs of a benchmark |
| `__init__.py` | `NativeEstimator` (ctypes) |
| `parity_check.py` | per-query comparison of the native and Python paths |
| `corr_index.py` | `CorrNormIndex`: in-memory `corr_norms` lookup |

## Build

```bash
bash src/corrbound/native/build.sh        # -> src/corrbound/native/libcorrnative.so
```

`/usr/bin/gcc` is used unless `CORRBOUND_CC` is set. Flags: `-O3 -march=native -funroll-loops -fPIC`;
the kernels `tensor_ip.c` and `ckernel.c` additionally `-fopenmp -mno-avx512f -fno-tree-vectorize
-frounding-math -DUSE_OMP`. It needs x86-64 with AVX2; `build.sh` exits with code 3 otherwise.
`CORRBOUND_MARCH=-march=x86-64-v3` gives a portable build.

## Blobs

```bash
.venv/bin/python -m corrbound.native.export_blobs --benchmark stats    [--R 15000]  [--verify]
.venv/bin/python -m corrbound.native.export_blobs --benchmark joblight [--R 250000] [--verify]
```

Inputs: `benchmarks/schemas/<bench>_schema.json`, the DuckDB statistics DB
`data/duckdb/<bench>_duckdb.db` (tables `norms`, `*_mcv`, `*_histogram`), and
`output/tensor_objs/dict_vectors_k_way_join_<bench>_<R>.pkl` + `dict_vectors_two_way_join_<bench>.pkl`
(`--tensor-dir DIR` for another directory). Outputs in `output/native/<bench>/`: `stat_index.bin`,
`tensor_<R>.bin` and an export report (`export_all_<R>.json`, or `export_stat_<R>.json` /
`export_tensor_<R>.json` with `--only stat|tensor`). Re-export whenever the DuckDB statistics or the
pickles change; `scripts/run_estimation_optimized.py` records the inputs of each blob in
`output/native/<bench>/{stat_index,tensor_<R>}.source.json` and re-exports a blob when they change or
when it is missing.

Date literals are encoded as wall-clock epoch seconds (`timegm`). String MCV values are supported;
string range predicates are rejected.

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

`estimate` parses the query once more with the Python parser (the Berge LP builder needs the Python
`JoinGraph`), maps the native pool ids to the Python ones, fetches the correlation norms and calls
`corrbound.solver.main.run_solver(jg, statistics, dot_stats, corr_norms, method="berge")`.
`use_tensor=False` gives a statistics-only (LpBound) native path. `threads=` sets the OpenMP threads of
the k-way kernels. `nt_fetch` uses static scratch buffers: one call at a time per process.

## Parity check

```bash
.venv/bin/python -m corrbound.native.parity_check --benchmark stats    --threads 8
.venv/bin/python -m corrbound.native.parity_check --benchmark joblight --threads 8
```

For every query it runs the Python path and the native path on the same DuckDB DB and pickles and
compares statistics, predicate ids, k>=3 values, 2-way values and final estimates. Output:
`results/reproduced/estimation_time_optimized/<bench>/parity_<bench>_R<R>.json` (+ `_per_query.csv`).
The 2-way inner products differ by floating-point rounding, because the Python path computes them in
float32 and the native path in float64.

## Per-query timing

```bash
# prerequisites: .venv, data/duckdb/<bench>_duckdb.db with statistics tables,
#   output/tensor_objs/ pickles (scripts/build_tensors.py), the C++ runner (scripts/build_cpp.sh),
#   LP JSONs output/lp_json/<bench>/corrbound_d_R<R>/ (scripts/export_lps.py --variant corrbound_d).
# libcorrnative.so and the blobs are built automatically if missing or stale.
.venv/bin/python scripts/run_estimation_optimized.py --benchmark joblight --threads 8
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats    --threads 8
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats --quick          # first 10 queries

# one query: estimate + timing breakdown on stdout, writes no files
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats \
    --sql "SELECT COUNT(*) FROM badges as b, users as u, posts as p WHERE b.UserId = u.Id AND p.OwnerUserId = u.Id AND u.UpVotes>=10 AND p.Score>=5;"
```

The script sets `CORRBOUND_MODE=tensor`, `BENCHMARK`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `OMP_NUM_THREADS=--threads`. Other options: `--R`, `--n-best` (5), `--py-reps` (3; 0 skips the
Python path), `--queries 1-20,33`, `--no-lp`, `--lp-json-dir`, `--lp-runs` (10), `--lp-invocations`
(3), `--lp-wait-min`, `--tensor-dir`, `--results-dir` (default `results/reproduced`; `results/quick`
with `--quick`/`--queries`), `--force`.

Per query it measures, in separate passes: the native call (best of 5 after one warm-up, per phase);
the correlation-norm lookup with `CorrNormIndex` and with DuckDB (results compared on every query);
the Python path (best of 3 per step); and the LP with `corrbound_parallel --parallel --warmup-pass` on
the LPs of all connected subqueries (median over `--lp-runs` within an invocation, minimum over
`--lp-invocations`). Optimized total = native call + correlation norms + LP.

Outputs in `results/reproduced/estimation_time_optimized/<bench>/`: `per_query.csv` (per-step times,
estimates, inner-product counts), `summary.json` (means, medians, min/max per step, settings, load
average, blob provenance), `lp_corrbound_d_<bench>_parallel.csv` (raw runner rows) and the parity
report. The script warns (`"saturated": true` in `summary.json`) when the 1-min load average reaches
85% of the hardware threads; more OpenMP threads than idle cores slows the kernels and the LP runner
down considerably.

## Limitations

- p_max = 10 (norm columns l0, l1..l10, l_inf) is compiled in.
- Grammar: `SELECT ... FROM t [AS] a, ... WHERE` conjunction (`AND`) of equi-joins `a.x = b.y` and
  `a.col OP literal` with OP in `= < <= > >=`; no OR/IN/LIKE/BETWEEN/NULL tests. The SELECT list is
  ignored. Date literals must be `'YYYY-MM-DD HH:MM:SS'`.
- Where the Python fetcher raises on a degenerate catalog state, `nt_fetch` returns an error.
- The k>=3 kernels round toward +inf, so a rounded value is never below the exact one.
- Correlation norms and the LP construction are Python.
- Blobs are derived files and are not versioned; rebuild them with `export_blobs` after rebuilding
  the DuckDB statistics.
