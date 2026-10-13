# CorrBound-s: sketch experiments (Fig 1, Table 1, Table 2, Fig 3)

CorrBound-s (paper Sec. 4) replaces the exact degree vectors by **Fast-AMS sketches**: for every
(relation, join column) and every MCV / histogram bucket of the lp-norm statistics it stores three
`rows x cols` sketch matrices (hash families 1, 2 and 1·2). At estimation time the 2-way and 3-way
inner products of a query are estimated from those sketches (median over the rows) and fed to the
CorrBound LP. The code is `src/corrbound/sketches/` (identical to the paper-era `lpbound/sketches/` up to the
package rename, plus a clearer error when kwisehash is missing).

| paper item | what | produced by | output (under `results/reproduced/`) |
|---|---|---|---|
| Fig 1 (CorrBound-s boxes) | estimates, 5x4096 JOBlight / 5x512 STATS | `scripts/run_sketches.py` | `accuracy_acyclic/<b>/corrbound_s_<b>_r5_c<cols>.csv` |
| Table 1 (CorrBound-s, first summand) | mean per-query sketch inner-product time (ms) | same run | `accuracy_acyclic/<b>/gip_time_corrbound_s_<b>_r5_c<cols>.json` (`mean_ms`) |
| Table 1 (CorrBound-s, second summand) | LP build+solve of all subqueries (C++ HiGHS) | `scripts/export_lps.py --benchmark <b> --variant corrbound_s` (needs the sketches of `run_sketches.py`), then `scripts/run_lp_timing.py --benchmark <b> --variant corrbound_s`; `reproduce.sh --core --with-sketches` / `--full` run both. Its LPs differ from CorrBound-d's (no join-correlation rows, only 2-/3-way sketch rows) | the `corrbound_s` entry of `estimation_time/<b>/summary_<b>.json`; without these steps it is a placeholder with CorrBound-d's LP time (`reused_from: corrbound_d`), flagged in the table caption |
| Table 2 (CorrBound-s row) | sketch build time (s) / space (MiB) | same run | `precompute/<b>/sketch_time_r5_c<cols>.json` (`sketch_hash_sketches_generation`), `precompute/<b>/sketch_sizes_r5_c<cols>.json` (`sketch_size`) |
| Fig 3 | STATS, inputs pre-filtered by the predicates: CorrBound-s 5x10k vs UCISketch 5x10k/100k/1M | `scripts/run_sketches.py --prefiltered` | `sketch_prefiltered/stats/{corrbound_s,ucisketch}_stats_r5_c<bins>.csv` |

Every comparison with the paper is written next to the output as `*_vs_paper.json`.

## Setup

CorrBound-s needs two OPTIONAL dependencies that the rest of the package does not:

* **PyTorch (CPU)**, `torch==2.5.1` from `https://download.pytorch.org/whl/cpu`
  (also the pyproject extra `sketches`).
* **kwisehash**, the k-wise independent hash functions (a PyTorch C++ extension) from UC Irvine's
  *fast-multi-join-sketch* code (Heddes, Nunes, Givargis, Nicolau, SIGMOD 2024):
  <https://github.com/mikeheddes/fast-multi-join-sketch> (public; pinned to commit
  `c66c1486679f6eea4f78d703550050a83153360b`, the version the paper used). It is not on PyPI.

```bash
scripts/setup_env.sh && scripts/setup_data.sh      # base environment + DuckDB databases (see README)
scripts/setup_sketches.sh                           # torch CPU + clone and build kwisehash (~2-4 min)
scripts/setup_sketches.sh --kwisehash-src /path/to/fast-multi-join-sketch   # offline: use a local checkout (copied, never modified)
```

`setup_sketches.sh` installs into `.venv` (override with `VENV_DIR`), clones into
`build/fast-multi-join-sketch/` (git-ignored) and builds with `/usr/bin/g++`
(`CORRBOUND_CXX` to override). Requirements: git, a C++17 compiler, the Python headers. kwisehash's
`setup.py` links `-lomp` (LLVM OpenMP); when no `libomp.so` is visible (Debian/gcc only ships
libgomp) the script points `-lomp` at gcc's `libgomp.so` through a shim directory, which is the same
OpenMP runtime torch uses. It is idempotent and ends with a smoke test of `SignHash`/`BinHash`-style
calls. Tested here: uv path (clone) 1:59 min, pip-only path without uv (clone) 3:42 min, local-source
override 1:41 min (all including the torch download).

**License.** kwisehash is distributed under UC Irvine's non-commercial "Commercial reservation"
license (+ BSD notice); this repository is MIT. Therefore kwisehash is **not vendored** here: it is
downloaded from its public upstream at setup time and built locally (non-commercial research use).
Likewise the UCISketch per-query estimates in `output/uci_sketches_precomputed/` are *outputs* of
that code (produced by the authors with it), not the code itself.

Without torch/kwisehash, `scripts/run_sketches.py` (Fig 1 path) stops with a clear message
(`--allow-missing-deps` turns this into a warning with exit code 0); `scripts/make_figures.py` and
`scripts/make_tables.py` then fall back per file to the shipped paper results in `results/paper/`
(marked as fallback in their output). The Fig 3
path (`--prefiltered`) needs neither torch nor kwisehash.

## Run

All commands from the repo root; the scripts set `CORRBOUND_MODE`, `BENCHMARK`,
`OPENBLAS_NUM_THREADS=1` and `OMP_WAIT_POLICY=PASSIVE` themselves.

```bash
.venv/bin/python scripts/run_sketches.py                         # Fig 1 / Tables 1-2: STATS 5x512 + JOBlight 5x4096 (~5-6 min)
.venv/bin/python scripts/run_sketches.py --benchmark stats --quick   # smoke test: full sketch build, first 10 queries (~3 min)
.venv/bin/python scripts/run_sketches.py --prefiltered --bins 10000  # Fig 3 CorrBound-s + UCISketch (STATS, ~30 s)
.venv/bin/python scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000   # all Fig 3 sketch sizes (~2 min)
.venv/bin/python scripts/run_sketches.py --compare-only [--prefiltered]   # only redo the paper comparison
```

`scripts/run_sketches.py` runs one process per benchmark:
`benchmarks/experiments/accuracy_acyclic.py` (see `--help`), which can also be used directly, e.g.
`--benchmark stats --rows 5 --cols 512 --seed 0 --repeats 3 --threads 4`, `--queries 1,2,3`,
`--reuse-sketches` (skip the build if `output/sketches/` holds sketches of the same
benchmark/rows/cols/seed), `--mode prefiltered --bins N`.

What a Fig 1 run does:
1. checks that the DuckDB DB has the lp-norm statistics (`norms`, `*_mcv`, `*_histogram`; built by
   `scripts/build_statistics.py --in-place`, which `reproduce.sh` runs when they are missing; `setup_data.sh`
   builds only the base tables; built here with the paper config if missing);
2. seeds torch (`--seed`, default 0; the hash seeds come from torch's RNG) and builds the sketches with
   `generate_sketch_stats` (timed; pickles `output/sketches/<b>_hash_{1,2,1_2}_joins.pkl`, whose total
   size (MB = 2^20 bytes) is the Table 2 space);
3. estimates all queries with CorrBound (LP via OR-Tools GLOP; join-correlation norms off, as in the
   paper's sketch runs);
4. times the GIP (Table 1): a NumPy batch kernel with the same arithmetic as the torch code
   (elementwise products, row sums, median over the hash rows) computes all 2-/3-way sketch inner
   products of a query in one call, single-threaded; the sketch matrices are looked up before timing.
   Per query, the fastest of `--kernel-n-best` (10) warm calls; `mean_ms` is the mean over the queries.
   Every result is checked against the torch estimate (`parity`); the torch path's own time (fastest of
   `--repeats` runs, and the first run) is kept under `python_torch_path`. The load average is recorded
   in every timing JSON.

`--threads` (default 4) sets torch/OpenMP threads. The sketch build is dominated by DuckDB
group-by queries; on the loaded development machine (load 30-40 on 48 threads) 24 torch threads made
the STATS build *slower* (243 s) than 4 threads (127 s) or 1 thread (130 s).

## Fig 3: how the pre-filtered CorrBound-s numbers are produced

Paper Sec. 7.6: in UCISketch's default setting "the predicates are filtered in a preprocessing step
and the estimator is called for a join query without predicates … we build the sketches for
CorrBound-s and UCISketch on the pre-filtered data. For CorrBound-s, all other statistics are computed
as before." In the code (paper-era `test_sketch_special_settings`, result dirs
`lpbound_with_uci_sketch_bin_<bins>`), this is CorrBound with
`uci_sketch_enabled=True, uci_sketch_num_tables=3, uci_sketch_bin_number=<bins>`:
for every connected 2- and 3-relation subquery whose relations share one join-variable class, the
join size estimated by a 5 x `<bins>` count sketch built on the **filtered** relations is added to the
LP as an inner-product constraint (non-positive sketch estimates are skipped;
`corrbound/uci_sketches/fetch_uci_sketch_estimates.py`). These
per-subquery sketch estimates were computed with the UCISketch code on the filtered inputs and are
shipped in `output/uci_sketches_precomputed/stats_sub_bin_<bins>_medians_5.csv` (one row per
subquery of `benchmarks/workloads/stats/stats_subqueries.csv`, same order). UCISketch's own Fig 3
numbers are its full-query estimates in `stats_bin_<bins>_medians_5.csv` (re-collected, not re-run:
third-party code). The LP part is re-computed here; it is deterministic.

The paper-era fetcher read `output/workloads/<b>/sub_plan_queries/<b>_sub_queries.sql`; it now falls
back to the shipped `benchmarks/workloads/<b>/<b>_subqueries.csv` (verified: same 2577 STATS / 696
JOBlight subqueries in the same order).

## What is reproduced (measured on the development machine)

Development machine: 2x Xeon Silver 4214 (48 threads), shared (the load of every run is recorded in
its timing JSON). CorrBound-s was run twice: a first run on 2026-09-23 (load average 25-42) and a
re-run of the seed-0 Fig 1 / Table 1 / Table 2 inputs on 2026-09-24 (load 10-18). **The snapshot
`results/authors_run_2026-09-24/` holds the re-run**; the README quotes its values. Full
run `scripts/run_sketches.py` (first run): STATS 195 s, JOBlight 104 s wall-clock; `--prefiltered`
with 4 bins values 108 s.

**Fig 3 (pre-filtered STATS) is reproduced exactly.** CorrBound-s at 5x1k, 5x10k, 5x100k and 5x1M:
max |log2(ours/paper)| over the 146 queries = 8.5e-14, 7.1e-15, 1.1e-14, 7.1e-15 (LP round-off only).
UCISketch 5x1k..5x1M: identical to the paper files (re-collected third-party estimates). The same
path also runs for JOBlight (`--prefiltered --benchmark joblight`, not plotted in the paper): at 5x10k it
matches the authors' `lpbound_with_uci_sketch_bin_10000/joblight` result (working repository, not in `results/paper/`) to 3.6e-15 (70 queries).

**Fig 1 (CorrBound-s).** The Fast-AMS hash seeds are random, so per-query estimates depend on the
seed; the per-query differences to the paper's file are of the same size as those between two of
our seeds. With a fixed `--seed` our runs are bit-identical (also across thread
counts and between the two runs; a `--quick --with-sketches` run gives the snapshot's STATS seed-0
estimates exactly). Estimation error = max(1,est)/max(1,true):

| | paper | ours seed 0 (`results/authors_run_2026-09-24`) | ours seeds 0-4 (range) | \|log2 ours/paper\| median / q90 / max (seed 0) | \|log2\| between our seeds median / q90 / max |
|---|---|---|---|---|---|
| STATS 5x512: median error | 6.37 (IQR 1.91-56.9) | 9.23 (IQR 2.31-51.3) | 6.43-9.23 | 0.25 / 2.27 / 6.28 | 0.28 / 2.41 / 9.79 |
| JOBlight 5x4096: median error | 1.67 (IQR 0.94-4.36) | 1.75 (IQR 0.91-3.48) | 1.37-1.86 | 0.41 / 1.28 / 3.83 | 0.35 / 1.75 / 8.89 |

The JOBlight paper median (1.67) lies inside the range of our seeds (1.37-1.86); the STATS paper
median (6.37) lies just below it (6.43-9.23). Our seed-0 medians lie inside the paper's IQR on both
benchmarks.

**Table 1 (CorrBound-s GIP part, ms per query, mean over queries).** Paper: 1.9 (JOBlight),
1.08 (STATS). Ours (NumPy batch kernel, 1 thread, fastest of 10 calls per query; 2026-09-24, load
1.5): **0.52 / 0.11**, with 0 of 601 / 1,569 joins differing from torch. The torch path itself takes
1.13 / 0.82 ms (best of 3). `scripts/run_sketches.py --reuse-sketches` redoes the estimates and this
timing from the existing sketches (~50 s).

**Table 2 (CorrBound-s).** Space: 57.24 MiB (JOBlight, paper 57.24) and 71.44 MiB (STATS, paper
71.41; the sparse/dense choice per sketch matrix depends on the hash seed). Sketch build time
(single runs, 4 torch threads): JOBlight 85.6 s in the snapshot (re-run, load 15-18) and 87.1 s in
the first run (seeds 1-4: 87.5-90.6 s), paper 64.10 s; STATS 105.1 s in the snapshot (load 10-15)
and 144.1 s in the first run (seeds 1-4: 123.9-129.4 s), paper 90.38 s. The build is dominated by
one DuckDB group-by per MCV / histogram bucket, so it scales with the machine and its load.

## Troubleshooting

* `No mode selected` and exit status 0 from `corrbound.acyclic.corrbound` means the sketch modules
  could not be imported with `CORRBOUND_MODE=sketches` (torch or kwisehash missing). The scripts here
  check the imports first and print the install hint instead.
* `RuntimeWarning: invalid value encountered in log2` during estimation: a sketch estimated a
  negative join size (possible with Fast-AMS); the value is passed to the LP unchanged.
* kwisehash build fails: see `build/fast-multi-join-sketch/build.log`; typical causes are missing
  Python headers (`python3.11-dev`) or a conda compiler on `PATH` (the script forces `/usr/bin/g++`).
