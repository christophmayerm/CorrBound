# LP exchange format of the C++ timing runner (`corrbound_parallel`)

The LP time in Table 1 ("a + **b**" for the CorrBound variants) is measured by the C++
runner `src/corrbound/cpp_solver/corrbound_parallel` (HiGHS, OpenMP). It does not build
LPs itself. It reads LPs that the Python side exports as JSON, one LP per subquery. This
file specifies that exchange format, the LP semantics, the runner's command line, and its
output CSVs, so that an exporter can be written from it.

Build: `scripts/build_cpp.sh`. It produces
`src/corrbound/cpp_solver/corrbound_parallel/build/corrbound_parallel` with an RPATH to
`libhighs.so`, so `LD_LIBRARY_PATH` is not needed.

## 1. Directory layout

```
<input-dir>/<benchmark>/                      e.g. <input-dir>/joblight/
  lattice_points_<q>.txt                      one integer L_q = number of subquery LPs of query q
  shannon_optimized_<q>_subq_<l>.json         for l = 0 .. L_q-1
  query_stats_ineq_<q>_subq_<l>.json
  query_vars_<q>_subq_<l>.json
  objective_function_<q>_subq_<l>.json
```

* `<q>` is a positive integer query id (JOBlight 1..70, STATS 1..146). Query ids are
  **discovered** from the `lattice_points_<q>.txt` files present, so gaps are allowed.
* `<l>` is 0-based and contiguous. The runner does not care which subquery gets which `l`.
  To keep per-subquery estimates traceable (Postgres injection, parity checks), the
  exporter should use the row order of `benchmarks/workloads/<bench>/<bench>_subqueries.csv`
  and may write a sidecar file, e.g. `subqueries_<q>.json` (`l -> tables`). The runner ignores
  any extra files.
* `--full-queries` mode uses one LP per query, with the same four files named
  `<kind>_<q>.json` (no `_subq_<l>`) and no `lattice_points` file.

## 2. The four JSON files of one LP

Let `n` be the number of LP variables. Variable ids are the integers `0 .. n-1`, and JSON
object keys are always the id **as a string**. All numbers are plain JSON numbers.
JSON has no `inf` or `nan`.

| file | JSON type | content |
|---|---|---|
| `query_vars_*.json` | object `{"<id>": "<name>"}` | exactly the ids `0..n-1`. Names are informational: only `n` is used. By convention the name is the entropy term, e.g. `"h_0MI_1_4"`. |
| `objective_function_*.json` | object `{"<id>": coef}` | objective coefficients. Missing ids get 0. The sense is always **maximise**. Coefficients may be non-integer (the runner reads doubles). |
| `shannon_optimized_*.json` | array of rows `{"variables": {"<id>": coef}}` | Shannon rows (monotonicity and submodularity, "Berge-optimised" subset): **`A_row · h ≥ 0`** |
| `query_stats_ineq_*.json` | array of rows `{"variables": {"<id>": coef}, "rhs": r}` | statistics rows (ℓp-norm, dot-product, corr-norm): **`0 ≤ A_row · h ≤ r`**, with `r` in **log2** units |

* A row lists only its nonzero coefficients.
* The runner rejects ids outside `0..n-1` and names the file. It also rejects
  `query_vars` files whose ids are not exactly `0..n-1`.
* Legacy form, also accepted: the rows may instead be a JSON **object** whose values are
  rows, e.g. `{"Statistics_Ineq_1": {"variables": {...}, "rhs": 3.0, "lower_greater": "L", "id": 1}}`.
  This is what LpBound's `create_input_files.py` wrote. Keys and extra fields are ignored.
  Rows are then taken in the key order of nlohmann/json (sorted), which changes the
  objective only by floating-point noise (measured: 1.4e-14 in log2).

## 3. LP semantics

With `h ∈ R^n` (entropies in bits):

```
maximise    Σ_i  c_i · h_i                              (objective_function)
subject to  A_sh · h  ≥ 0                               (shannon_optimized, one row each)
            0 ≤ A_st · h ≤ rhs                          (query_stats_ineq, one row each)
            0 ≤ h_i < ∞  (HiGHS upper bound 1e30)
estimate  = 2^objective
```

* HiGHS options: `presolve=off` and logging off. The simplex runs on a warm `Highs`
  object, one per thread, reused across LPs (`clearModel` + `passModel`).
* The **lower bound 0 on the statistics rows** is inherited from the LpBound code and
  kept so that timings stay the same. It is redundant for every row type the Python LP
  uses (`Σ h(XY_i) − (k−1)·h(X)`, `p·h(XY) − (p−1)·h(X)`, `(p+q+1)·h(XYZ) − p·h(X) − q·h(Y)`),
  because these are non-negative whenever the monotonicity rows hold. If an exporter emits a
  row whose value can legitimately be negative, check with `--sequential` that the C++
  estimates match Python.
* `rhs` must be finite. A negative `rhs` usually makes the LP infeasible. The Python LP
  writes `log2(statistic)`, so a statistic of 0 must be handled by the exporter the same way
  the Python path handles it. It cannot be written as `-inf`.
* Non-optimal HiGHS status (infeasible, unbounded, …): the runner writes `estimate = nan`
  and prints a warning on stderr.
* The Shannon rows in the Python LP are usually written `A·h ≤ 0`. **Negate** them for this
  file, as `src/corrbound/solver/lp_export.py` does.

Reference implementation of these semantics. It was verified against the runner on 126
sample LPs, with a maximum relative difference of 1e-15 in log2:

```python
import json, numpy as np
from scipy.optimize import linprog

def solve_lp_json(d, suffix):             # suffix = "3_subq_7" or "3"
    ld = lambda k: json.load(open(f"{d}/{k}_{suffix}.json"))
    n = len(ld("query_vars")); c = np.zeros(n)
    for i, v in ld("objective_function").items(): c[int(i)] = v
    rows = [(r["variables"], np.inf) for r in ld("shannon_optimized")] + \
           [(r["variables"], r["rhs"]) for r in ld("query_stats_ineq")]
    A = np.zeros((len(rows), n)); hi = np.array([u for _, u in rows])
    for k, (r, _) in enumerate(rows):
        for i, v in r.items(): A[k, int(i)] = v
    fin = np.isfinite(hi)
    res = linprog(-c, A_ub=np.vstack([A[fin], -A]), b_ub=np.concatenate([hi[fin], np.zeros(len(rows))]),
                  bounds=(0, None), method="highs")
    return -res.fun                          # log2 bound; estimate = 2 ** (-res.fun)
```

## 4. Worked example

Query `R(x,y) ⋈ S(y,z)`. Relation R has 256 distinct `y`, each with degree 4, and S has
1024 distinct `y`, each with degree 4. So:

* |R| = 2^10 and |S| = 2^12.
* ‖deg_R(x|y)‖₂ = 2^6 and ‖deg_S(z|y)‖₂ = 2^7.
* ‖deg(·|y)‖∞ = 2^2 for both relations.

Variables: `h_R = h(xy)`, `h_S = h(yz)`, `h_y = h(y)`. The objective is the Berge
decomposition `h(xyz) = h(xy) + h(yz) − h(y)`. Statistics rows use the LpBound form
`p·h(XY) − (p−1)·h(X) ≤ p·log2‖deg(Y|X)‖_p`; for p = ∞ this becomes `h(XY) − h(X) ≤ log2 max-degree`.

`demo/lattice_points_1.txt`:
```
1
```
`demo/query_vars_1_subq_0.json`:
```json
{"0": "h_R", "1": "h_S", "2": "h_y"}
```
`demo/objective_function_1_subq_0.json`:
```json
{"0": 1, "1": 1, "2": -1}
```
`demo/shannon_optimized_1_subq_0.json` (`h(xy) − h(y) ≥ 0`, `h(yz) − h(y) ≥ 0`):
```json
[{"variables": {"0": 1.0, "2": -1.0}},
 {"variables": {"1": 1.0, "2": -1.0}}]
```
`demo/query_stats_ineq_1_subq_0.json`:
```json
[{"variables": {"0": 1.0}, "rhs": 10.0},
 {"variables": {"1": 1.0}, "rhs": 12.0},
 {"variables": {"0": 2.0, "2": -1.0}, "rhs": 12.0},
 {"variables": {"1": 2.0, "2": -1.0}, "rhs": 14.0},
 {"variables": {"0": 1.0, "2": -1.0}, "rhs": 2.0},
 {"variables": {"1": 1.0, "2": -1.0}, "rhs": 2.0}]
```
The rows are, in order: p=1 for R and S (cardinalities), p=2 for R and S, and p=∞ for R and S.
The LP optimum is 12, reached for example at `h_R=10, h_y=8, h_S=10`. The estimate is
therefore 2^12 = 4096, the same as the degree bound `|R|·maxdeg_S`.

```
$ corrbound_parallel --sequential --input-dir <dir-containing-demo> --output-dir out --n-runs 3
$ cat out/lp_demo_sequential.csv
query_id,run_id,lattice,build_ns,solve_ns,estimate
1,1,0,18775,173158,4096
1,2,0,12384,139913,4096
```

## 5. Command line

```
corrbound_parallel [--parallel|-p | --sequential|-s (default) | --full-queries|-f]
                   --input-dir DIR [--benchmark NAME] [--output-dir DIR | --output-file PATH]
                   [--tag NAME] [--n-queries N] [--skip 29,31] [--n-runs 5] [--warmup-pass]
```

* **Data directory.** With `--benchmark B` the runner reads `DIR/B/`. Without it, it reads
  `DIR` itself if `DIR` holds `lattice_points_*.txt` (full-queries mode: `query_vars_<q>.json`),
  otherwise the only sub-directory of `DIR` that does. The benchmark name is that directory's
  name.
* **Output file.** The default is `<output-dir>/lp_<tag>_<parallel|sequential|full_queries>.csv`,
  where `tag` defaults to the benchmark name. Following the repo convention, call it with
  `--tag corrbound_d_joblight` and `--output-dir results/reproduced/estimation_time/joblight`
  to get `lp_corrbound_d_joblight_parallel.csv`.
* `--n-queries N` keeps only query ids ≤ N, and `--skip` removes ids. Nothing is skipped by
  default. The old hard-coded skip list is now the `--skip` option.
* `--n-runs N` (default 5): each query is run N times and run 0 is a warm-up that is not
  written.
* Threads: `OMP_NUM_THREADS` (use ≤ 24 on a shared 48-thread host). Each OpenMP thread owns
  its own `Highs` object.
* stdout ends with a per-query median over the timed runs and the mean over queries.

**Timed region.** This is unchanged from LpBound's `lpbound_parallel.cpp`. The timer (`std::chrono::steady_clock`, ns) covers only the CSR build from in-memory
row maps, `passModel`, and `Highs::run()`. JSON parsing happens before any timing.
`--parallel` times the wall clock of the `#pragma omp parallel for` over all L_q subquery LPs
of a query. This is the Table 1 LP number: take the mean over queries of the per-query
statistic over runs.

**Noise.** Measured on the shared 48-thread host with load average about 20–26, using a
JOB-join sample (42 LPs per query) and 24 threads. Steady-state
parallel totals are 1.1–1.2 ms per query. However, the first query's early runs are often
5–15 ms, a cold start of OpenMP and HiGHS worker threads. Over 8 invocations with
`--n-runs 5`, 14 of the 32 timed runs of query 1 were above 3 ms. With `--warmup-pass`, which
solves every LP once untimed before timing, it was 3 of 32. `--warmup-pass` is off by
default so that the default matches the original method. For Table 1, use
`--parallel --warmup-pass --n-runs 10` and the per-query **median**.

## 6. Output CSVs

| mode | header | notes |
|---|---|---|
| `--parallel` | `query_id,run_id,total_time_ns` | one row per (query, timed run). The wall clock covers all subquery LPs of the query solved concurrently. |
| `--sequential` | `query_id,run_id,lattice,build_ns,solve_ns,estimate` | one row per (query, timed run, subquery `l`). `estimate = 2^objective`, printed with 17 significant digits (`nan` if not optimal). Use `run_id == 1` rows for parity checks against Python: `log2(estimate)` is the LP optimum. |
| `--full-queries` | `query_id,run_id,build_ns,solve_ns,estimate` | one LP per query |

`run_id` starts at 1 because run 0 is never written. The full-query estimate of query `q`
is the estimate of the subquery `l` that covers all relations, as defined by the exporter's
ordering.

## 7. Provenance, and changes from the ported runner

`corrbound_parallel.cpp` is based on LpBound's `lpbound_parallel.cpp` (via the authors'
follow-up prototype). The changes are:

* The benchmark and query ids are discovered from the input directory, replacing the
  hard-coded `benchmarks` list and query counts.
* `--benchmark`, `--skip`, `--n-runs`, `--output-file` and `--warmup-pass` are new.
* Objective coefficients are read as doubles (was: `get<int>`).
* ns counters are 64-bit (was: `int`).
* The sequential CSV header is `build,solve` (was: `lattice,runtime`).
* The estimate is written as `2^objective` at full precision (was: the log2 value with 6 digits).
* Output is named `lp_<tag>_<mode>.csv` (was: `runtimes_<tag>_lpbound_optimized_full_lattice_<mode>.txt`).
* Files that cannot be opened or parsed, and out-of-range ids, are reported as errors.

Verification, done when porting:

* `--sequential` on a JOB-join sample (3 queries, 126 LPs) matches the old binary's output
  within its 6-digit rounding (max |Δlog2| 4.3e-5) and scipy `linprog` from §3 (1e-15 relative).
* `--full-queries` on a JOB-join sample (20 LPs) matches the Python LP optimum (max |Δlog2| 2.5e-14).
* Both results were obtained with HiGHS 1.7.2, and again with 1.11.0.

## 8. Legacy / unused code in `src/corrbound/cpp_solver/`

A `grep` over `src/`, `benchmarks/` and `scripts/` found nothing that imports, calls or builds
the following files. They are kept for provenance only:

* `corrbound_parallel/constraints.py` parses LP-format (`.lp`) dumps (e.g. the paper's
  `results/lps_{joblight,stats}_subqueries/lp_<q>_<s>.lp`) into Shannon and statistics row
  dicts via `lbound_berge_all_constraints`. The driver that turned those into the JSON files
  (`create_input_files.py`) is in the LpBound repository. The earlier CorrBound runner read no
  objective file; it maximised the last variable
  (the joint entropy that `get_submod_optimized` appends). That flow is replaced by exporting
  the JSON directly from the Python LP.
* `src/` (`lp_construction.cpp/.h`, `lp_construction_wrapper.pyx`, `setup.py`,
  `test_powerset.cpp`) together with the top-level `CMakeLists.txt` and
  `compile.sh` form an early elemental-Shannon LP prototype plus a powerset test. They expect
  HiGHS at `cpp_solver/HiGHS`, and `build_cpp.sh` does not build them.
* `utils.py` (`create_variable_mappings`) is not referenced anywhere.
* `corrbound_parallel/output/init.txt` is a placeholder.
