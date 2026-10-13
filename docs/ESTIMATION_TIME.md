# Table 1: estimation time

A CorrBound cell of Table 1 reads "GIP + LP": the mean over the 70 JOBlight / 146 STATS queries of the time
to compute the generalized inner products (GIP) of a query and of all its connected subqueries, plus the time
to build and solve the LPs of all those subqueries. LpBound has no GIP. Fig 4 labels its boxes with the same
GIP time for each rank R.

## What is measured

**GIP, CorrBound-d/-e** (`gip_time_corrbound_d_<bench>_R<R>.json`, written by
`benchmarks/experiments/accuracy_acyclic_tensor.py` after it has computed the estimates of rank R).
- **What is computed.** Every 2- to 5-way generalized inner product of the query's connected relation subsets,
  with the default tensor variant `all` (the one that produces the estimates).
- **Implementation.** The native C kernels of `src/corrbound/native` (`libcorrnative.so`: `tensor_ip.c`,
  `ckernel.c`), driven by `corrbound.tensor.gip_timing`. The blobs are built on demand from the pickles into
  `output/native/<bench>/tensor_<R>.bin`; the JOBlight R=9M blob is 762 MB, takes 4–10 s to build and peaks at
  3.1 GiB RSS. The blobs of all 14 ranks take 2.8 GB of disk.
- **Timed.** Only the GIP phase of `nt_fetch`, timed in C (`CLOCK_MONOTONIC`). It covers:
  - the candidate degree-vector rows of every (alias, join column), taken from the resolved predicate ids;
  - the 2-way dots of the float32 SVD embeddings;
  - the 3- to 5-way kernels (OpenMP);
  - the minimum per relation subset.
- **Not timed.** SQL parsing, the statistics and MCV/histogram-id lookups, copying the results out, and all
  Python code.
- **Repetitions and threads.** Per query, 1 untimed warm-up call and then 10 timed calls; the reported time is
  the fastest call. The kernels use 8 OpenMP threads (`--gip-threads`, `--gip-n-best`). A second pass with 1
  thread is stored under `single_thread`.
- **Parity.** Every native value is checked against the Python path (`CompressedTensor`) for the same query and
  stored under `parity`:
  - 3- to 5-way values are identical;
  - 2-way values differ by at most 1.8e-6 relative, because the native code accumulates in float64 and NumPy
    in float32.
- The Python implementation's own GIP time (first call per query) is kept under `python_paper_path`.

**GIP, CorrBound-s** (`gip_time_corrbound_s_<bench>_r5_c<cols>.json`, written by
`benchmarks/experiments/accuracy_acyclic.py`, run by `scripts/run_sketches.py`).
- **Before timing (untimed).** The sketch matrices of each 2- and 3-way join are looked up by predicate, with
  the same lookups as `corrbound.sketches`.
- **Timed.** One NumPy call per query computes all of its joins:
  - elementwise products in int32;
  - per-row sums in int64;
  - the lower median over the rows of the hash families.

  This is the same arithmetic as the torch code. The kernel runs single-threaded; per query, the fastest of 10
  warm calls is reported (`--kernel-n-best`).
- **Parity.** Every result is checked to equal the torch estimate: 0 of 1,569 (STATS) and 0 of 601 (JOBlight)
  joins differ.
- The torch path's own time is kept under `python_torch_path`.

**LP** (`estimation_time/<bench>/summary_<bench>.json`, `scripts/run_lp_timing.py`).
- **Solver.** The C++ HiGHS runner, one warm HiGHS instance per thread, 24 OpenMP threads. It solves the LPs
  of all subqueries of a query in parallel.
- **Metric.** Per query, the median wall time over 10 runs × 3 invocations; the table reports the mean over
  the queries.
- **Inputs.** The LPs are exported from the Python path by `scripts/export_lps.py`. Their settings (including
  `tensor_variant: all`) are recorded in `output/lp_json/<bench>/<variant>/export_report.json`.
- **Parity.** Every exported LP is re-solved and matches the Python optimum.

## Commands

```bash
.venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark stats joblight --R all  # estimates + GIP JSONs, ~3 min per benchmark
.venv/bin/python scripts/run_sketches.py --reuse-sketches                                              # CorrBound-s (existing sketches): ~50 s
for B in stats joblight; do for V in lpbound corrbound_d corrbound_e corrbound_s; do
  .venv/bin/python scripts/export_lps.py --benchmark $B --variant $V       # STATS 9-10.5 min, JOBlight 2.6-4.7 min per variant
  .venv/bin/python scripts/run_lp_timing.py --benchmark $B --variant $V    # STATS 22-26 s, JOBlight 7-9 s
done; done
.venv/bin/python scripts/run_estimation_paper.py --print-only             # Table 1 lines
.venv/bin/python scripts/make_tables.py --source reproduced               # tables/table1_estimation_time{,_vs_paper}.tex
```

`scripts/run_estimation_paper.py` (without `--print-only`) runs the GIP, export and LP-timing steps for
LpBound, CorrBound-d and CorrBound-e. If a step's outputs already exist, it skips that step. It redoes a GIP
JSON that has no `implementation` field. With `--gip-impl python`, the accuracy experiment reports the Python
path's time instead of the native one. It also falls back to the Python time, with a warning, if the native
library cannot be built.

## Result on our host

Measured on 2026-09-24 on 2x Xeon Silver 4214 (48 hardware threads). The 1-minute load average was 1.3–3.0
during the GIP passes. During the LP runs it was 1.4 before the first run and 6.6–10.2 afterwards (see
`load_avg` in the JSONs).

Table 1 (ms; paper in parentheses):

| | JOBlight | STATS |
|---|---|---|
| LpBound (LP only) | 0.23 (1.5) | 0.34 (1.6) |
| CorrBound-d | 0.54 + 0.29 (8.48 + 0.74) | 0.14 + 0.49 (3.57 + 0.96) |
| CorrBound-s | 0.52 + 0.27 (1.9 + 0.74) | 0.11 + 0.39 (1.08 + 0.94) |
| CorrBound-e | 5.63 + 0.27 (59.13 + 0.75) | 0.53 + 0.46 (5.97 + 0.96) |

GIP with 1 thread (`single_thread`): JOBlight CorrBound-d 3.70 ms and CorrBound-e 35.9 ms; STATS
CorrBound-d 0.69 ms and CorrBound-e 3.62 ms.

Fig 4 GIP labels (JOBlight, ms; 8 threads / 1 thread (paper)):

| R | 50k | 100k | 250k | 500k | 750k | 1M | 9M |
|---|---|---|---|---|---|---|---|
| 8 threads | 0.13 | 0.24 | 0.54 | 1.09 | 1.70 | 2.28 | 5.63 |
| 1 thread | 0.77 | 1.50 | 3.70 | 7.70 | 11.84 | 15.61 | 35.90 |
| paper | 3.2 | 4.57 | 8.48 | 14.57 | 20.6 | 26.2 | 59.13 |
