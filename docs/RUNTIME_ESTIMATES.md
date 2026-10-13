# Runtime estimates of `reproduce.sh`

All times are wall-clock times measured on the development machine: 2x Intel Xeon Silver 4214
(48 hardware threads), 188 GiB RAM, Debian 12, repository and data on NFS. The machine is **shared**:
the 1-minute load average from other users' jobs was 1-45 during the measurements. Expect ±30%
between runs, and different absolute numbers on other hardware. The step names are those of
`./reproduce.sh --dry-run`, which prints the plan of a mode with these estimates; the end-of-run summary
(`logs/reproduce_<mode>_<timestamp>.summary.tsv`) lists the estimate next to the measured time of every step.

**One source of truth.** The per-mode totals below are the sums that `./reproduce.sh <mode> --dry-run`
prints (the "estimate" column of the step table); the README, `reproduce.sh --help` and `docs/DOCKER.md`
quote the same numbers.

## Projected totals

| mode | what | projected (this machine) | measured |
|---|---|---|---|
| `--figures-only` | Fig 1-4 + Tables 1-3 from `results/paper`; plus the figures/tables/COMPARISON.md of `results/reproduced` if it exists | ~25 s (+40 s-4 min for `setup_env` on a fresh clone) | **5-21 s** (6 steps: 14-21 s; only the paper steps: 5-8 s; up to 18 s on the first run after creating the venv, which builds matplotlib's font cache) |
| `--quick` | STATS smoke test (see the step table) | ~9 min (dry-run: 9.1 min; 14.2 min with `--with-sketches`) | **4.9 min** (22 steps, 2026-09-24 14:42, load ~2-6). The setup steps were no-op reruns there (setup_env 10 s, build_cpp 1.8 s). On a fresh machine add ~3 min for setup_env + build_cpp, and ~2-4 min for setup_sketches with `--with-sketches` |
| `--core` | Fig 1, 2, 3 (pre-filtered), 4, Table 1, 2, optimized-vs-paper table; both benchmarks, all ranks | **~1 h 29 min** (dry-run: 88.9 min) + IMDB download (1.2 GB) on the first run | **74.3 min** as one command, `./reproduce.sh --core` on a fresh clone with the changes of commit 927b583 (2026-09-24 14:46-16:00, load 2-25, `CORRBOUND_IMDB_DIR` pointing to an existing IMDB copy, 8 compile jobs; all 39 steps `ok`; step summary `results/authors_run_2026-09-24/logs/reproduce_core_20260924_144605.summary.tsv`). Its estimates agree with the snapshot's in every file: 0 queries differ by more than 1%; max \|Δlog2\| ≤ 3.8e-13 for STATS, SM, Fig 3 and LpBound, and ≤ 9.4e-5 for the JOBlight tensor ranks, whose pickles were rebuilt from the fresh statistics |
| `--core --with-sketches` | + CorrBound-s (Fig 1 sketch boxes, Table 1/2 rows) | ~1 h 50 min (dry-run: 1.84 h) | – |
| `--full` | + PostgreSQL Fig 5 / Table 3 (3 runs per query and estimator) | **~3 h 45 min** (dry-run: 3.75 h; the PostgreSQL evaluation is ~1.9 h of it), plus 15-25 min for the PostgreSQL container (image build and IMDB load) | – |

With `--resume`, an interrupted run continues after the last successful step. `--skip-tensors` saves
~10 min, but only while the DuckDB statistics are unchanged (see `./reproduce.sh --help`).

## Step table

Q/C/F = step is part of `--quick` / `--core` / `--full`. "Estimate" is the value `reproduce.sh`
prints. Sources: our runs of the individual steps and of the modes above (step summary of the
one-command `--core` run: `results/authors_run_2026-09-24/logs/reproduce_core_20260924_144605.summary.tsv`),
the `wall_s` / timing fields of the JSON files under `results/authors_run_2026-09-24/`, and
`docs/POSTGRES.md`.

| step | command (abridged) | Q | C | F | measured on this machine | estimate | peak RAM |
|---|---|---|---|---|---|---|---|
| setup_env | `scripts/setup_env.sh` | x | x | x | 40 s fresh (uv); 1-4 min with venv+pip (186-226 s measured on a network filesystem, no output while pip runs); rerun 11 s | 40 s (uv or existing venv), 3 min (pip) | – |
| setup_data | `scripts/setup_data.sh` (DuckDB DBs; IMDB) | x (STATS) | x | x | STATS DB 3.8 s, JOBlight DB 159 s (IMDB CSVs on NFS); rerun 0.2-0.4 s; IMDB download not measured (1.2 GB) | 5 s / 2.8 min | – |
| build_cpp | `scripts/build_cpp.sh` (HiGHS v1.7.2 clone+build, runner, LpFlow) | x | x | x | 119-133 s fresh with 48 compile jobs (149 s on a loaded host with `JOBS=8`, now the default: min(nproc, 8, MemAvailable / 0.5 GB)); the HiGHS compile alone: 38 s with 16 jobs, 49 s with 8; 1.7 s rerun | 2.2 min | – |
| build_native | `src/corrbound/native/build.sh` | x | x | x | 4.9-5.0 s | 5 s | – |
| setup_sketches | `scripts/setup_sketches.sh` (torch CPU + kwisehash) | (x) | (x) | x | 1:59 min (uv), 3:42 min (pip only); rerun 10-16 s | 3 min | – |
| statistics_stats | `scripts/build_statistics.py --benchmark stats` (timed on a DB copy) | x | x | x | 95-116 s (lp-norm ~50 s + corr norms ~50 s); 75 s per pass with the current statistics timing; 76 s in the latest `--quick` run | 1.8 min | 0.8 GB |
| statistics_joblight | `scripts/build_statistics.py --benchmark joblight` | | x | x | 23.6-33 s + 34-66 s DB copy (4 GB) | 1.7 min | – |
| tensors_stats | `scripts/build_tensors.py --benchmark stats` (7 ranks + 2-way SVD) | x (R=15000) | x | x | 105 s all ranks (DuckDB extraction 82 s, decompositions 1-2 s each, 2-way SVD 11-13 s); 122 s with `--repeat 2` | 2.1 min / 1.7 min | 2.2 GB |
| tensors_joblight | `scripts/build_tensors.py --benchmark joblight` | | x | x | 489 s = 8.2 min (DuckDB extraction 367 s, 7 decompositions 5-6 s each, 2-way SVD 64-76 s); 631 s with `--repeat 2` | 8.3 min | 7.9 GB |
| accuracy_stats | `accuracy_acyclic_tensor --benchmark stats --R all --lpbound` | x (5 q, R=15000) | x | x | 180 s for 146 q x 7 ranks incl. the native GIP timing (21-26 s per rank) + ~30 s LpBound; `--quick`: < 10 s | 3.7 min / 10 s | – |
| accuracy_joblight | `... --benchmark joblight --R all --lpbound` | | x | x | 188 s for 70 q x 7 ranks incl. the native GIP timing and building the missing native blobs (R=9M: 762 MB, 4-10 s) + ~20 s LpBound | 3.5 min | – |
| (accuracy_subq_stats) | `... --benchmark stats --subqueries --R d --lpbound`: not in any mode, since no figure or table uses the STATS subquery estimates (run it by hand if wanted) | | | | 11 min (2x 2577 subqueries: 301 s CorrBound-d + ~300 s LpBound) | – | – |
| accuracy_subq_joblight | `... --benchmark joblight --subqueries --R d --lpbound` | | x | x | 2.6 min (2x 696 subqueries; CorrBound-d 68 s) | 2.7 min | – |
| cyclic_corrbound_e | `scripts/run_cyclic.py --mode corrbound_e --recompute-stats` | x (10 q) | x | x | 623 s (SM precompute 3x ~37 s + 400 LPs 513 s); `--quick 10`: 48 s (incl. one precompute pass) | 10.4 min / 50 s | – |
| cyclic_lpbound | `scripts/run_cyclic.py --mode lpbound` (LpFlow) | x (10 q) | x | x | 105 s; `--quick 10`: 3.1 s | 1.8 min / 5 s | – |
| sketch_prefiltered | `scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000` (Fig 3, no torch) | x (10000) | x | x | 108 s (24-29 s per bins value); `--quick` (10000): 22 s | 1.8 min / 25 s | – |
| sketches | `scripts/run_sketches.py` (CorrBound-s 5x512 STATS, 5x4096 JOBlight) | (x) | (x) | x | 299 s (STATS 195 s, JOBlight 104 s; sketch build dominates); `--benchmark stats --quick`: 2.0 min | 5 min / 2.2 min | – |
| native_blobs_{stats,joblight} | `.venv/bin/python -m corrbound.native.export_blobs --verify` | x | x | x | STATS 2-4 s, JOBlight 3-6 s | 5 s | – |
| native_parity_{stats,joblight} | `.venv/bin/python -m corrbound.native.parity_check` | x (10 q) | x | x | STATS 16 s, JOBlight 7 s | 20 s / 10 s | – |
| lp_export_stats_{lpbound,corrbound_d,corrbound_e} | `scripts/export_lps.py --benchmark stats --variant V` | x (3 q; lpbound, -d) | x | x | 541 / 601 / 627 s (2577 subquery LPs + 146 full LPs through the Python path, then re-solved for parity; 8 exports running in parallel); `--quick` (3 queries): 2-4 s each | 10 min each / 5 s | – |
| lp_export_joblight_{...} | `scripts/export_lps.py --benchmark joblight --variant V` | | x | x | 157 / 177 / 284 s (8 exports running in parallel) | 2.7-3.3 min | – |
| lp_timing_{stats,joblight}_{...} | `scripts/run_lp_timing.py` (C++ HiGHS, parallel + sequential + full-query parity) | x (3 q) | x | x | parallel part 22-26 s (STATS), 7-9 s (JOBlight) per estimator; ~1 min / ~20 s in total; `--quick`: 0.7 s | 60 s / 20 s (quick 3 s) | – |
| lp_export_{stats,joblight}_corrbound_s | `scripts/export_lps.py --benchmark B --variant corrbound_s` (CorrBound-s's own LPs, from the sketches of the `sketches` step) | | with `--with-sketches` | x | 599 s (STATS, 2577 + 146 LPs) / 169 s (JOBlight, 696 + 70 LPs), 8 exports in parallel | 10 min / 2 min | – |
| lp_timing_{stats,joblight}_corrbound_s | `scripts/run_lp_timing.py --benchmark B --variant corrbound_s` | | with `--with-sketches` | x | 25 s / 7 s | 60 s / 20 s | – |
| table1_lines | `scripts/run_estimation_paper.py --print-only` | x | x | x | < 3 s | 3 s | – |
| optimized_{joblight,stats} | `scripts/run_estimation_optimized.py` (native path + C++ LP; also records the Python implementation's wall time) | x (3 q) | x | x | JOBlight 21 s, STATS 60 s (`--threads 8`); `--queries 1-3`: 3.6 s | 20 s / 70 s (quick 5 s) | – |
| postgres_check + postgres_eval | `scripts/run_postgres_evaluation.py --num-runs 3` | (x, `--quick`, TrueCard/LpBound/Postgres) | | x | 1 h 45 min (the snapshot's run: 70 q x 4 estimators x 3 runs + Q68 plans on PostgreSQL 18.3 on this machine); `--quick` 57 s (incl. computing the CorrBound-d subquery estimates) | 1.9 h / 40 s | PostgreSQL: 4 GB shared buffers + 2 GB work_mem per node |
| figures_paper, tables_paper | `scripts/make_figures.py --source paper`, `make_tables.py --source paper` | | x | x | 6-10 s, 0.6-0.8 s (incl. pdflatex) | 10 s, 1 s | – |
| table_optimized, figures_reproduced, tables_reproduced, compare_with_paper | `make_table_optimized.py`, `make_figures.py`, `make_tables.py`, `compare_with_paper.py` | x | x | x | < 1 s, 7-10 s, < 1 s, 1.2 s | 14 s | – |

(x) = only with `--with-sketches` / `--with-postgres`.

The one-command `--core` run of 2026-09-24 14:46 (fresh clone, load 2-25; `reproduce_core_20260924_144605.summary.tsv`)
measured per step: setup_env 30 s, setup_data 2.2 min, build_cpp 2.1 min, statistics 75 s / 28 s (built in
the DB), tensors 1.8 / 8.5 min, accuracy 3.6 / 4.1 min, accuracy_subq_joblight 2.1 min, cyclic 7.2 min + 75 s,
sketch_prefiltered 78 s, native blobs + parity 20 s / 12 s, LP exports STATS 6.2 / 7.2 / 10.2 min and JOBlight
1.9 / 2.3 / 5.5 min (LpBound / CorrBound-d / CorrBound-e), LP timings 8-27 s each, optimized path 31 s / 88 s,
figures and tables 21 s.

Not included in the totals:
- the IMDB download (1.2 GB from `https://event.cwi.nl/da/job/imdb.tgz`, extracted to 3.7 GB), which
  depends on the bandwidth;
- the Docker image builds: about 10 min for `corrbound`, +3 min with `WITH_SKETCHES=1`, and 3-5 min
  for `corrbound-pg13` (estimates; the images were not built on the development machine);
- the first start of the PostgreSQL container, which loads `imdb` and `imdblight` (10-20 min,
  an estimate, not measured on our host).

## Where the time goes (`--core`, ~1 h 29 min)

1. LP JSON exports for Table 1 (~39 min): every one of the 2577 STATS and 696 JOBlight subqueries goes
   through the Python path three times (LpBound, CorrBound-d, CorrBound-e).
2. Cyclic SM queries (~12 min): 400 GLOP LPs for CorrBound-e.
3. Tensor pickles (~10 min): mostly the DuckDB degree-vector extraction (one `GROUP BY` query per MCV
   value and histogram bucket; JOBlight 6 min).
4. Accuracy runs (~10 min): all ranks + LpBound of both benchmarks with the GIP timing, and the JOBlight
   subquery estimates (the input of the PostgreSQL run).
5. Everything else: ~18 min (the dry-run total is 88.9 min).
6. With `--with-sketches` (`--full`): + CorrBound-s sketches (~5 min + ~3 min setup) and its LP exports and
   timing (~13 min); `--full` then adds the PostgreSQL evaluation (~1.9 h).

## Memory

- `--quick`: on a fresh clone the peak is the C++ build (`build_cpp`): 2.8 GB total RSS with the default
  8 compile jobs (sampled over all processes of the build; 4.5 GB with 16 jobs, 6.4-9.6 GB with 48, the
  old default `nproc` on our host). The default is min(nproc, 8, MemAvailable / 0.5 GB); `--jobs 4` lowers
  the peak on a small machine. Once the builds exist, the peak is 1.9 GB total RSS, sampled every 2 s over
  all processes of the run (in `tensors_stats`; 2.2 GB peak RSS of the full STATS build). Other steps: statistics 0.8 GB,
  cyclic 0.9 GB, sketches 0.6 GB. 4 GB of RAM is enough.
- `--core`: below 10 GB. In the one-command run on a fresh clone the total RSS of all processes (sampled
  every 3 s) peaked at 9.6 GB in the C++ build with 48 compile jobs (2.8 GB with the default of 8 now); the
  JOBlight DuckDB build reached 4.1 GB and the JOBlight tensor build peaks at 7.9 GB. The
  STATS statistics build uses < 1 GB. The accuracy runs hold at most one k-way pickle
  (JOBlight R=9M: 0.55 GB on disk) plus the 2-way pickle (41 MiB). 16 GB RAM is enough.
- `--full`: add PostgreSQL. `shared_buffers = 4GB` and `work_mem = 2GB` per hash/sort node (paper
  settings) mean at least 16 GB for PostgreSQL alone.

## Disk

| item | size |
|---|---|
| `.venv` | 0.5 GB (+0.7 GB torch with the sketches) |
| `data/duckdb` | JOBlight 4.0 GB, STATS 0.14 GB, SM 15 MB |
| `data/datasets/imdb` | 3.7 GB, plus 1.2 GB for `imdb.tgz` during the download |
| `output/tmp_statbuild` | 4 GB transient copy while `statistics_joblight` runs |
| `output/tensor_objs` | 1.8 GB for all ranks of both benchmarks |
| `output/{native,lp_json,sketches,sm}` | 2.8 (blobs of all 14 ranks) + 0.24 + 0.13 + 0.02 GB |
| `third_party/HiGHS` (build) | 61 MB |
| PostgreSQL data directory (`--full`) | ~20 GB |
