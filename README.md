# CorrBound: Cardinality Estimation Accounting for Inter- and Intra-relation Correlations

This repository is the SIGMOD 2026 Availability & Reproducibility (ARI) package of the paper

> Christoph Mayer, Haozhe Zhang, Mahmoud Abo Khamis, Kyle Deeds, Dan Olteanu, and Dan Suciu.
> **CorrBound: Cardinality Estimation Accounting for Inter- and Intra-relation Correlations.**
> Proc. ACM Manag. Data (PACMMOD) 4, 1 (SIGMOD 2026), Article 19, February 2026.
> <https://doi.org/10.1145/3786633>

CorrBound is a pessimistic cardinality estimator for multi-join queries (acyclic or cyclic) with
equality and range predicates. Its estimate is the optimal value of a linear program (LP). The LP's
constraints are Shannon inequalities and three kinds of data statistics:
- the ℓp-norms of degree sequences that LpBound uses;
- statistics on the correlation between the join columns of one relation (intra-relation);
- generalized inner products (GIP) of the degree vectors of join columns in different relations
  (inter-relation).

The paper evaluates three variants:
- **CorrBound-e** keeps the degree vectors exact.
- **CorrBound-d** compresses them with a low-rank tensor decomposition.
- **CorrBound-s** compresses them with sketches.

CorrBound extends [LpBound](https://github.com/fdbresearch/LpBound) (SIGMOD 2025) and is built on
the LpBound code base.

**Where the artifact lives.** Source repository: <https://github.com/christophmayerm/CorrBound>
(issues: <https://github.com/christophmayerm/CorrBound/issues>). **The repository is not public yet**:
until the artifact is submitted, these URLs return HTTP 404. Permanent archive of the evaluated
version: **TODO (authors, before submission): make the repository public, tag the evaluated commit,
archive the tag on Zenodo, and put the DOI, the tag and its commit hash here.** Reviewers check out
that tag.

**Badges targeted:** *Artifacts Available*, *Artifacts Evaluated*, *Results Reproduced*.
A single master script, [`reproduce.sh`](reproduce.sh), does the following:
- builds everything;
- runs the experiments;
- regenerates every figure (PDF/PNG) and every LaTeX table of the paper's Sec. 7.

It runs in Docker ([`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml)) or on
bare metal.

**What is where**

| path | content | in git |
|---|---|---|
| [`src/corrbound/`](src/corrbound) | the library. Python: SQL parsing, statistics, tensor and sketch compression, the LP. C++: [`cpp_solver/`](src/corrbound/cpp_solver) (HiGHS runner that times the LPs), [`LpFlow/`](src/corrbound/LpFlow) (flow bound for cyclic queries). C: [`native/`](src/corrbound/native) (optimized estimation pipeline) | yes |
| [`benchmarks/`](benchmarks) | workloads (JOBlight 70, STATS 146, SM 400 queries, plus the subqueries), schemas, experiment code in [`benchmarks/experiments/`](benchmarks/experiments) | yes |
| [`scripts/`](scripts) | setup and build scripts, experiment drivers, [`make_figures.py`](scripts/make_figures.py), [`make_tables.py`](scripts/make_tables.py), [`compare_with_paper.py`](scripts/compare_with_paper.py) | yes |
| [`results/paper/`](results/paper) | the result files behind the paper's figures and tables, including all competitor estimators and the true cardinalities. Provenance: [`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md) | yes |
| `results/reproduced/`, `results/quick/` | the result files that the experiment scripts write (same layout as `results/paper/`); `--quick` writes `results/quick/` | no, generated |
| [`results/authors_run_2026-09-24/`](results/authors_run_2026-09-24) | snapshot of our own reproduced results, with the step summary of a one-command `--core` run in `logs/` (see [Section 3](#where-results-go-resultspaper-vs-resultsreproduced)) | yes |
| `figures/`, `tables/` | generated figures (PDF + PNG) and LaTeX tables: `figures/paper/`, `tables/paper/` from `results/paper/`; `figures/`, `tables/` from `results/reproduced/`; `figures/quick/`, `tables/quick/` from `--quick`; also `figures/[<subdir>/]provenance_<source>.json` (e.g. `figures/quick/provenance_reproduced.json`) and `tables/[<subdir>/]preview.{tex,pdf}` | only [`figures/paper/*.png`](figures/paper) and the snapshots [`figures/authors_run_2026-09-24/`](figures/authors_run_2026-09-24), [`tables/authors_run_2026-09-24/`](tables/authors_run_2026-09-24) |
| [`docs/`](docs) | long-form documentation; see [Documentation](#documentation) | yes |
| [`data/`](data) | STATS, DBLP and MCV CSVs, and DuckDB/PostgreSQL SQL scripts. IMDB (3.7 GB) is downloaded; the DuckDB databases are built | CSVs yes |
| `output/` | intermediate artifacts: tensor pickles, native blobs, LP JSON exports, sketches | only [`output/uci_sketches_precomputed/`](output/uci_sketches_precomputed) (UCISketch CSVs), the SQL templates `output/statistics_sql/*.sql` and `output/join_corr_norm_sql/stats_join_corr_norms.sql` (the statistics build rewrites and restores them), and `output/tensor_objs/__init__.py` |

## Contents

1. [Requirements](#1-requirements)
2. [Quick start](#2-quick-start)
3. [The master script](#3-the-master-script-reproducesh)
4. [Figure and table map](#4-figure-and-table-map)
5. [Optimized native path](#5-optimized-native-path)
6. [Known differences and caveats](#6-known-differences-and-caveats)
7. [Items not in the workflow](#7-items-not-in-the-workflow)
8. [Repository structure](#8-repository-structure)
9. [License, citation, contact](#9-license-citation-contact)

---

## 1. Requirements

### What we used

All times in this README were measured on the host below. The host is shared: the 1-minute load
average from other users' jobs was 1–45 during our runs (1–10 for the Table 1 and Table 2 timings).
Every timing JSON records the load. Timings are best-of-N or medians (Table 1 GIP: the fastest of 10
warm calls per query; Section 4). Treat absolute times as indicative.

| | our host (this package) | paper (Sec. 7.1) |
|---|---|---|
| CPU | 2x Intel Xeon Silver 4214 (24 cores, 48 hardware threads), AVX2 | Intel Xeon Silver 4214, "48 cores" |
| RAM | 188 GiB | 193 GB |
| OS | Debian 12 (bookworm), Linux 6.1 | Debian 10 (buster) |
| Python | 3.11 (3.11.14 in `.venv`; Debian 3.11.2 also tested; Docker: `python:3.11-bookworm`) | not stated |
| DuckDB (statistics) | **1.3.2** | **0.10.1** |
| LP solvers | estimates: OR-Tools 9.11 GLOP (the Python path of the authors' code); timing: **HiGHS 1.7.2** (C++ runner, LpFlow) | HiGHS 1.7.2 |
| PostgreSQL (Fig 5, Table 3) | **18.3** + pg_hint_plan 1.8.0 (a local server). The Docker service uses PostgreSQL 13 + pg_hint_plan 1.3.11 (tag `REL13_1_3_11`) | **13.14** + pg_hint_plan |
| compilers | gcc/g++ 12.2 (Debian), cmake 3.25.1 (Debian) and 3.29 | – |
| Python packages | pinned in [`requirements.txt`](requirements.txt): numpy 1.26.4, scipy 1.15.3, pandas 2.2.3, ortools 9.11.4210, sqlparse 0.5.3, matplotlib 3.10.1, psycopg2-binary 2.9.10, … Optional, for CorrBound-s only: torch 2.5.1+cpu and kwisehash | – |

### What a reviewer needs

- **CPU.** x86-64 with AVX2 for every mode except `--figures-only` (bare metal). The native k-way
  kernels use 256-bit intrinsics; the C++ LP runner, the native pipeline and kwisehash are compiled with
  `-march=native` (HiGHS and LpFlow with generic flags). ARM, for example Apple Silicon, is not
  supported: run `--figures-only` there on bare metal (Python only; on macOS first
  `brew install bash coreutils` and put coreutils' `gnubin` directory first in `PATH`, see below). The Docker image also compiles the
  native code; without AVX2 it is built without it (untested, see [`docs/DOCKER.md`](docs/DOCKER.md)).
  More cores make the runs faster: the timing steps use up to
  `min(24, nproc/2)` OpenMP threads (`--threads N` changes this). Absolute times on a laptop differ
  from the paper's server.
- **Software (bare metal).** Python 3.11 with `venv` and headers (Debian: `python3.11`,
  `python3.11-venv`, `python3.11-dev`; where the distribution has no 3.11, e.g. Ubuntu 24.04, install
  `uv`, which downloads Python 3.11 itself, or set `BASE_PYTHON=/path/to/python3.11` for
  `scripts/setup_env.sh` and `./reproduce.sh`; see Section 2), `gcc`/`g++`, `make`,
  `cmake`, `git`, `curl`, `tar`, **bash ≥ 4 and GNU coreutils** (`reproduce.sh` uses associative arrays
  and `realpath -m` and stops with a message otherwise; macOS ships bash 3.2 and BSD tools).
  Optional:
  - [`uv`](https://github.com/astral-sh/uv), which makes the setup faster;
  - `pdflatex`, which compiles `tables/preview.pdf`;
  - a PostgreSQL ≥ 13 server with pg_hint_plan, for Fig 5 and Table 3.

  Docker needs only Docker with Compose.
- **Network.** PyPI and GitHub (HiGHS v1.7.2 is cloned at build time). The IMDB download
  (<https://event.cwi.nl/da/job/imdb.tgz>, 1.2 GB) is needed unless you point `CORRBOUND_IMDB_DIR`
  at an existing copy. `--with-sketches` also needs download.pytorch.org and GitHub
  (kwisehash, see [`docs/SKETCHES.md`](docs/SKETCHES.md)). The Docker build also needs Docker Hub
  (`python:3.11-bookworm`, `postgres:13-bookworm`), the Debian mirrors (deb.debian.org, apt in both
  images), apt.postgresql.org (apt-archive.postgresql.org with `PG_IMAGE=postgres:13.14-bookworm`), and
  GitHub for pg_hint_plan (and kwisehash with `WITH_SKETCHES=1`).

| mode | RAM | disk (besides the checkout) | data needed | runtime on our host |
|---|---|---|---|---|
| `--figures-only` | small (plotting only; not measured) | ~0.5 GB (Python venv without torch) | none (reads `results/paper/`) | 5–21 s measured (+ the venv on a fresh clone) |
| `--quick` | peak 2.8 GB on a fresh clone (measured, all processes), in the HiGHS build of `build_cpp` with the default 8 compile jobs (fewer if less RAM is available; `--jobs 4` lowers it further); ~2.2 GB once the builds exist (the STATS tensor build) | ~1 GB (venv ~0.5 GB, STATS DuckDB 0.14 GB, STATS pickles 0.09 GB, native blobs 0.1 GB, HiGHS build 0.06 GB, LpFlow build 0.06 GB, SM files 0.02 GB: `output/sm/` 17 MB and `data/duckdb/sm_dblp_duckdb.db` 7 MB), if you run `./reproduce.sh --quick` alone (Option B); `--with-sketches` adds `build/` (kwisehash, 0.09 GB) and ~0.7 GB of torch in the venv | STATS and DBLP only (in git) | ~9 min |
| `--core` (default) | peak **< 10 GB** (all processes, sampled every 3 s in an earlier one-command run: 9.6 GB, in its C++ build with 48 compile jobs; the JOBlight tensor build peaks at 7.9 GB); 16 GB is enough | ~14 GB. IMDB CSVs 3.7 GB, DuckDB databases 4.2 GB (JOBlight 4.0 GB, STATS 0.14 GB), tensor pickles 1.8 GB (all ranks, both benchmarks), native blobs 2.8 GB (all 14 ranks: the accuracy step times the GIP of every rank with the native kernels), LP JSONs 0.24 GB, venv ~0.5 GB. Temporarily: +1.2 GB IMDB archive during the download, and +4.0 GB for a DB copy when existing statistics are only re-timed. Docker adds ~2.5 GB of images | + IMDB | ~1 h 29 min estimated (plus the IMDB download); **74 min measured** as one command on a fresh clone with the changes of commit 927b583 (39/39 steps `ok`) |
| `--full` | + PostgreSQL: `shared_buffers` 4 GB, `work_mem` 2 GB; give it ≥ 16 GB | + ~20 GB PostgreSQL data (`imdb` + `imdblight`), + 0.8 GB torch, + 0.13 GB sketches | + IMDB loaded into PostgreSQL | ~3 h 45 min (projected; PostgreSQL evaluation ~1.9 h of it) |

The per-step durations are in [Section 3](#measured-runtime-per-step) and in
[`docs/RUNTIME_ESTIMATES.md`](docs/RUNTIME_ESTIMATES.md). All mode totals in this package are the sums
that `./reproduce.sh <mode> --dry-run` prints. The Docker disk and memory budget is in
[`docs/DOCKER.md`](docs/DOCKER.md).

---

## 2. Quick start

### Option A: Docker

> **Docker was validated statically.** The images were not built on our host (no access to the
> Docker daemon). We validated `Dockerfile`, `docker-compose.yml` and `docker/postgres/` as follows:
> - `docker compose config` accepts the compose file;
> - hadolint was run;
> - the Debian packages and base-image tags were checked;
> - every command the images run was executed on bare metal.
>
> See [`docs/DOCKER.md`](docs/DOCKER.md). On bare metal, every setup script and every experiment step
> ran on our host. `./reproduce.sh --figures-only`, `--quick` and `--core` ran end to end as single
> commands (`--core` on a fresh clone: 74 min, 39/39 steps ok). The additional steps
> of `--full` ran individually; see
> [`docs/RUNTIME_ESTIMATES.md`](docs/RUNTIME_ESTIMATES.md).

Build the image **on the machine that runs it**, because the native code is compiled with
`-march=native` (x86-64 with AVX2; Windows: see the note on line endings in
[`docs/DOCKER.md`](docs/DOCKER.md)). Run from the repository root:

```bash
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose build    # ~10 min (estimate): pip, HiGHS clone + build, C++/native builds; GIT_COMMIT goes into the logs
docker compose run --rm corrbound ./reproduce.sh --figures-only  # figures/tables from results/paper, seconds
docker compose run --rm corrbound ./reproduce.sh --quick         # smoke test, STATS only, ~9 min
docker compose run --rm corrbound ./reproduce.sh --core          # everything but CorrBound-s and PostgreSQL, ~1 h 29 min
# reuse an existing IMDB copy instead of downloading it:
CORRBOUND_IMDB_DIR=/abs/path/to/imdb_csv docker compose run --rm corrbound ./reproduce.sh --core
```

`--full` needs the `postgres` service. Build the image with `WITH_SKETCHES=1`; otherwise the
CorrBound-s dependencies are reinstalled inside the container on every run. Follow these steps in
order (from [`docs/DOCKER.md`](docs/DOCKER.md)). If you use an existing IMDB copy, `CORRBOUND_IMDB_DIR`
must be set for **every** `docker compose` command, including `up -d postgres` (export it, or put it
in a `.env` file next to `docker-compose.yml`); otherwise PostgreSQL initializes from the empty volume:

```bash
export CORRBOUND_IMDB_DIR=/abs/path/to/imdb_csv                  # optional: an existing IMDB copy (see above)
WITH_SKETCHES=1 GIT_COMMIT=$(git rev-parse --short HEAD) docker compose --profile postgres build   # both images
docker compose run --rm corrbound ./reproduce.sh --setup-only   # downloads IMDB into the volume, builds the DuckDB DBs
docker compose up -d postgres                                   # PostgreSQL 13 + pg_hint_plan; loads imdb + imdblight
docker compose logs -f postgres                                 # wait for "CorrBound: IMDB loaded" (10-20 min, estimate)
docker compose run --rm corrbound ./reproduce.sh --full         # ~3 h 45 min (projected)
docker compose stop postgres
```

Outputs are bind-mounted into the checkout: `results/`, `figures/`, `tables/`, `output/`, `logs/`.
The container runs as root, so you may need `sudo chown -R "$USER" results figures tables output logs`
afterwards. The image has no LaTeX, so `tables/preview.pdf` is not built there (`cd tables && pdflatex
preview.tex` on the host). If your checkout was made with umask 077, run `chmod -R a+rX data/sql_scripts/postgres`
before starting the `postgres` service (its user cannot read the SQL scripts otherwise).

### Option B: bare metal (tested on Debian 12)

The master script runs the setup steps it needs itself (they are idempotent), so the shortest paths are:

```bash
./reproduce.sh --figures-only         # creates .venv if missing (~40 s with uv, 1-4 min with pip), then seconds
./reproduce.sh --quick                # STATS-only smoke test, ~9 min: sets up STATS only (no IMDB), writes results/quick, figures/quick, tables/quick
./reproduce.sh                        # = --core, ~1 h 29 min: also downloads IMDB and builds the JOBlight DuckDB DB
./reproduce.sh --full                 # + CorrBound-s and PostgreSQL (needs PG* environment variables, see Section 4, Fig 5), ~3 h 45 min
```

The same setup, step by step (what `reproduce.sh` runs; only needed if you want to run single
experiments by hand, Section 4):

```bash
scripts/setup_env.sh                            # .venv with Python 3.11 and the pinned requirements (~40 s with uv; 1-4 min with pip, slower on network filesystems; --with-sketches adds CPU torch)
scripts/setup_data.sh --benchmarks stats        # STATS symlinks, UCISketch CSVs, STATS DuckDB DB (~5 s): all that --quick needs
scripts/setup_data.sh                           # --core/--full: also IMDB (download 1.2 GB -> 3.7 GB CSVs, or CORRBOUND_IMDB_DIR=/path)
                                                #   and the JOBlight DuckDB DB (4.0 GB once its statistics are built, ~2.5 min, ~6 GB peak RAM)
scripts/build_cpp.sh                            # HiGHS v1.7.2 (clone + build), nlohmann/json, C++ LP runner, LpFlow (~2-2.5 min)
bash src/corrbound/native/build.sh              # optimized native pipeline libcorrnative.so (~5 s; needs AVX2)
scripts/setup_sketches.sh                       # optional, CorrBound-s only: CPU torch + kwisehash from GitHub (~2-4 min)
```

- `--skip-setup` skips the setup steps. Then `.venv`, the C++ LP runner and LpFlow (`scripts/build_cpp.sh`)
  must exist; the run header (and `--dry-run`) lists what is missing.
- Without `uv`, `scripts/setup_env.sh` prints only a one-line notice while pip installs the requirements
  (1–4 min).
- **Python 3.11 at a custom path** (no `python3.11` on `PATH` and no `uv`): set
  `BASE_PYTHON=/path/to/python3.11`, for `scripts/setup_env.sh` and for `./reproduce.sh` alike. `PYTHON`
  means something else in `reproduce.sh`: an interpreter that *already has* the requirements installed,
  used for every step instead of `.venv/bin/python`. If `PYTHON` points to a bare Python 3.11,
  `reproduce.sh` says so in its header and uses it as `BASE_PYTHON`.
- `CORRBOUND_IMDB_DIR=/path scripts/setup_data.sh` symlinks an existing directory with the 21 IMDB CSVs
  instead of downloading them. A relative path is resolved against the current directory, also when
  it is passed through `./reproduce.sh` (which runs every step from the repository root); the same
  holds for `CORRBOUND_DUCKDB_SRC_DIR`, `CORRBOUND_UCI_SKETCH_DIR`, `HIGHS_ROOT` and `KWISEHASH_SRC`.

Every setup script, including `src/corrbound/native/build.sh`, has `--help`.

---

## 3. The master script `reproduce.sh`

Run `./reproduce.sh --help` for the full interface and `./reproduce.sh <mode> --dry-run` for the
step plan with estimated durations and the exact commands. Three steps are shell functions of the
script (the data setup, the pickle check of `--skip-tensors`, the PostgreSQL connection check); for
them the dry run prints the script they call or describes the check.

| mode | what it runs | results → figures, tables | estimated time |
|---|---|---|---|
| `--figures-only` | `make_figures.py` and `make_tables.py` with `--source paper`, which write `figures/paper/` and `tables/paper/`. If `results/reproduced/` holds results, also `--source reproduced`, `make_table_optimized.py` and `compare_with_paper.py`. Needs only the Python venv (created first if missing): no data, no builds | `figures/paper/`, `tables/paper/` (+ `figures/`, `tables/`) | estimate 25 s; measured 5–21 s (up to 18 s on the first run after creating the venv, which builds matplotlib's font cache), + ~40 s–4 min for the venv on a fresh clone |
| `--quick` | smoke test of the whole pipeline on **STATS only**. Steps: setup (STATS only, no IMDB); STATS statistics; tensor pickles for R=15000 + 2-way; accuracy of 5 queries (CorrBound-d, LpBound); cyclic SM with 10 queries in both modes; Fig 3 at 5x10k; native blobs + parity (10 queries); LP export + C++ timing (3 queries); optimized path (3 queries); figures and tables. See [Checking a `--quick` run](#checking-a---quick-run) | `results/quick/` → `figures/quick/`, `tables/quick/` (never touches `results/reproduced/`) | ~9 min; measured 4.9 min (22 steps, 2026-09-24) with the setup steps already done (they then take seconds) |
| `--core` (default) | Steps: setup; statistics and all 7 tensor ranks of both benchmarks; accuracy of all ranks + LpBound, and the JOBlight subqueries (Fig 5 input); cyclic SM; Fig 3 (4 sketch sizes); native blobs + parity; LP exports + C++ LP timing (LpBound, CorrBound-d, CorrBound-e × 2 benchmarks); optimized path; all figures and tables from both sources; `COMPARISON.md`. Covers Fig 1 (without the CorrBound-s boxes), Fig 2, Fig 3, Fig 4, Table 1 (without CorrBound-s), Table 2 (without CorrBound-s) and the optimized-vs-paper table | `results/reproduced/` → `figures/`, `tables/` | ~1 h 29 min estimated; **74 min measured** as one command on a fresh clone with the changes of commit 927b583 (2026-09-24 14:46–16:00, load 2–25, IMDB CSVs from an existing copy; all 39 steps `ok`, step summary in the snapshot) |
| `--full` | `--core --with-sketches --with-postgres`: adds CorrBound-s (Fig 1, Tables 1–2) and Fig 5 / Table 3 | same | ~3 h 45 min (projected from the measured step times; `--full` has not run as one command: its sketch and PostgreSQL steps ran individually), + 15–25 min for the PostgreSQL container |
| `--setup-only` | env, data (IMDB, DuckDB), C++ and native builds | – | ~6 min + IMDB download |

Options:
- `--with-sketches`: CorrBound-s; runs `scripts/setup_sketches.sh`. With `--core`/`--full` it also exports and
  times CorrBound-s's own LPs for Table 1 (`export_lps.py` / `run_lp_timing.py --variant corrbound_s`).
- `--with-postgres`: Fig 5 and Table 3. Needs `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and
  `PGDATABASE`; the connection is checked right after the setup steps, before the experiments. The dry
  run warns if these variables are unset.
- `--skip-setup`
- `--skip-tensors`: reuse the pickles in `--tensor-dir`. Refused if the statistics are rebuilt in
  the same run.
- `--rebuild-statistics`
- `--results-dir DIR`: not `results/paper` and not the snapshot `results/authors_run_*` (both refused).
- `--tensor-dir DIR`: another directory for the tensor pickles. The native parity step is then left
  out of the plan, because `parity_check` reads the pickles from `output/tensor_objs/` only.
- `--threads N`: OpenMP threads of the timed LP runner (default min(24, nproc/2)) and of the optimized
  path (default min(8, nproc/2); Section 5 was measured with 8).
- `--jobs N`: parallel compile jobs (default min(nproc, 8, available RAM / 0.5 GB); a HiGHS compile job
  takes up to ~0.4 GB).
- `--resume`: skip steps that finished OK in an earlier run, unless an upstream step ran again since.
  The setup and build steps (`setup_env`, `setup_data`, `build_cpp`, `build_native`, `setup_sketches`;
  idempotent, seconds when done) and the figure/table steps always run. A statistics step that builds
  the statistics in the DB (because the DB has none, e.g. after `docker compose down -v`, or with
  `--rebuild-statistics`) always runs, and everything downstream of it runs again. The summary lists a
  skipped step as `resumed` and counts it as ok, and its estimate covers only the steps that ran.
- `--keep-going` (default) / `--stop-on-error`
- `--dry-run`

Every run writes `logs/reproduce_<mode>_<timestamp>.log` and a `.summary.tsv` with the estimated and
measured time and status of each step. A failed step skips only the steps that depend on it. The
figure, table and comparison steps still run; after a failed or skipped step they print a WARNING,
which is also written at the top of `COMPARISON.md`, because a file that an earlier run left in the
results directory is then still shown as reproduced.

### Checking a `--quick` run

`--quick` checks that every part of the pipeline runs; it is not a reproduction of the paper's numbers.
What it recomputes, on a few STATS/SM queries only:
- Fig 1: the STATS LpBound and CorrBound-d boxes (5 queries; `n=5` in the plot) and, with
  `--with-sketches`, CorrBound-s. All other boxes are `results/paper/` fallbacks, drawn grey and hatched,
  and listed in a red note under the figure. A series of at most 20 queries is also drawn point by
  point (red diamonds): with 5 queries a box can collapse to a dot, e.g. STATS CorrBound-d, whose 5
  quick queries are all estimated exactly (error 1, on the red line).
- Fig 2: CorrBound-e and LpBound on 10 SM queries (`n=` per box; the red group labels give the
  reproduced / all queries of each group, "not run" where none). Fig 3: CorrBound-s at 5x10k on all 146
  STATS queries. Fig 4 and Fig 5 are **not drawn** (no reproduced input).
- Table 1 and the optimized-vs-paper table: STATS cells from 3–10 queries; their captions say
  "Partial run" and give n. Table 2: the STATS and SM cells this run measured are full precompute
  runs, except that the SM time comes from one timed pass instead of the median of 3; its caption says
  "Partial run" and lists the cells this run measured (all others are marked `*` or `†`). Every
  `--quick` run re-times the SM precompute (`--recompute-stats`), so these cells are never left over from
  an earlier run. These timings cover 3–10 queries; the paper's numbers are means over all queries.

A `--quick` run is OK when:
1. the summary at the end of the log says `0 failed` (every step `ok`; with `--resume`, `resumed` steps
   count as ok);
2. in `results/quick/COMPARISON.md` ("Estimates"), every row has `>1%` = 0 and `max|dlog2|` below
   1e-6 (on our host: at most 1.4e-7), i.e. the queries of the subset are reproduced exactly. The one
   exception is CorrBound-s (`corrbound_s_*`, only with `--with-sketches`): its sketches are randomized,
   so its per-query estimates depend on the hash seed (see [Fig 1](#fig-1-estimation-errors-for-acyclic-queries-sec-72));
   check it against the snapshot instead (4.);
3. the parity step prints `-> PASS` (lines marked `EXPLAINED (float32 2-way dots)` are expected). With a
   custom `--tensor-dir` the parity step is not in the plan;
4. against the authors' snapshot,
   `.venv/bin/python scripts/compare_with_paper.py --results-dir results/quick --paper-dir results/authors_run_2026-09-24`
   writes `results/quick/COMPARISON_vs_authors_run_2026-09-24.md`: every "Estimates" row has `>1%` = 0.
   This includes CorrBound-s: with `--seed 0` (the default) its estimates equal the snapshot's
   exactly (`max|dlog2|` 0). (That file does not compare Tables 1 and 2: timings differ from run to run.)

Medians and timings over 3–10 queries (e.g. the SM medians in `COMPARISON.md`) differ from the paper's
full-workload numbers by construction. `results/quick/` accumulates across runs: a step that a later run
leaves out (e.g. `sketches` without `--with-sketches`) keeps the file of the earlier run, which the
figures and tables then still show as reproduced; delete `results/quick/` for a clean run.

**Step order matters.** The pipeline runs in this order:

statistics → tensor pickles → estimators (accuracy, GIP timing) → native blobs → LP exports →
LP timing → optimized path → figures/tables

The tensor pickles are built from the statistics tables of the DuckDB database: each pickle row is
addressed by the MCV or histogram-bucket id of a predicate value in that database. After a statistics
rebuild, the pickles and everything downstream are rebuilt. `reproduce.sh` enforces this; see
[notes §2](docs/REPRODUCIBILITY_NOTES.md#2-build-order-and-tensor-configuration).

### Measured runtime per step

Wall-clock times on our host (shared; load 1–45). More detail:
[`docs/RUNTIME_ESTIMATES.md`](docs/RUNTIME_ESTIMATES.md).

| step (script) | STATS | JOBlight | SM | feeds |
|---|---|---|---|---|
| Python env (`scripts/setup_env.sh`) | 40 s (uv); 1–4 min with pip (3.1–3.8 min measured on a network filesystem) | | | all |
| DuckDB database from CSV (`scripts/setup_data.sh` → `scripts/build_duckdb.py`) | 4 s | 159 s (+ IMDB download) | 0.5 s | all |
| C++ builds (`scripts/build_cpp.sh`, fresh HiGHS clone) | 119–149 s | | | Table 1, Fig 2 |
| native build (`src/corrbound/native/build.sh`) | 5 s | | | optimized path |
| statistics (`scripts/build_statistics.py`) | 75–116 s per pass | 23–33 s per pass (+34–66 s DB copy) | ~37–40 s per pass | Table 2 (LpBound) |
| tensor pickles, all 7 ranks + 2-way SVD (`scripts/build_tensors.py`) | 1.7 min (DuckDB extraction 81 s) | 8.2 min (DuckDB extraction 365 s) | – | Fig 1, Fig 4, Table 2 |
| … of which Table 2's metric (decomposition of rank R + 2-way SVD, R = 15k / 250k) | 12.2 s | 69.5 s | – | Table 2 |
| accuracy, 7 ranks (+ native GIP timing) + LpBound (`accuracy_acyclic_tensor --R all --lpbound`) | 3.0 min + ~0.5 min LpBound | 3.1 min + ~0.5 min LpBound | – | Fig 1, Fig 4, Table 1 GIP |
| accuracy of all subqueries (`--subqueries --R d --lpbound`) | 11 min (not run by `reproduce.sh`: no figure or table uses it) | 2.6 min | – | Fig 5 input (JOBlight only) |
| cyclic CorrBound-e + SM precompute (`scripts/run_cyclic.py --mode corrbound_e --recompute-stats`) | | | 10.4 min | Fig 2, Table 2 |
| cyclic LpBound (`--mode lpbound`) | | | 1.8 min (+ ~100 s if `precompute/sm/` is missing: it then recomputes the SM statistics) | Fig 2 |
| Fig 3 pre-filtered sketches, 4 sizes (`scripts/run_sketches.py --prefiltered`) | 108 s | | | Fig 3 |
| CorrBound-s sketches, optional (`scripts/run_sketches.py`) | 195 s | 104 s | | Fig 1, Tables 1–2 |
| LP export, per variant (`scripts/export_lps.py`) | 9–10.5 min | 2.6–4.7 min | | Table 1 |
| C++ LP timing, per variant (`scripts/run_lp_timing.py`) | 22–26 s parallel part, ~1 min in total | 7–9 s parallel part, ~20 s in total | | Table 1 |
| native blobs + parity (`.venv/bin/python -m corrbound.native.export_blobs`, `... parity_check`) | ~18 s | ~10 s | | optimized path |
| optimized native path (`scripts/run_estimation_optimized.py --threads 8`) | 60 s | 21 s | | optimized table |
| PostgreSQL evaluation, optional (`scripts/run_postgres_evaluation.py --num-runs 3`) | | 1 h 45 min (the snapshot's run; an earlier run: 1 h 54 min; `--quick`: 57 s) | | Fig 5, Table 3 |
| figures / tables / comparison | 7–10 s / < 1 s / ~1 s | | | all |

### Where results go: `results/paper` vs. `results/reproduced`

- **`results/paper/`** (in git): the result files the paper's figures were drawn from. They were
  collected from the authors' working repositories by
  [`scripts/collect_paper_results.py`](scripts/collect_paper_results.py) and renamed to one naming
  scheme. Every file's source is listed in
  [`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md).
  [`results/paper/paper_numbers.json`](results/paper/paper_numbers.json) holds the numbers of
  Tables 1–2 and Fig 4, transcribed from the PDF.
- **`results/reproduced/`** (generated): same layout, written by the experiment scripts.
  `--results-dir` redirects it; `reproduce.sh --quick` writes to `results/quick/` instead.
- **`--source paper`**: `make_figures.py` and `make_tables.py` read only `results/paper/` and write
  `figures/paper/` and `tables/paper/`. † = value as printed in the paper.
- **`--source reproduced`**: the results of *our* estimators (LpBound and the CorrBound variants) come
  from `--results-dir`. A file missing there **falls back to `results/paper/`, file by file**.
  Competitor estimators and true cardinalities always come from `results/paper/`. The provenance is
  recorded as follows:
  - every input is printed with its origin (`reproduced`, `paper-fallback` or `paper`);
  - the origins are written to `figures/[<subdir>/]provenance_<source>.json` (e.g.
    `figures/quick/provenance_reproduced.json` for `--quick`);
  - in the figures, a fallback box is grey and hatched `//`, a series with fewer than all queries is
    marked `n=…`, and a red note under the figure names the results directory and the fallbacks. A
    figure with no reproduced input at all is not drawn (e.g. Fig 4 in `--quick`);
  - in the `.tex` tables, `*` marks a value taken from `results/paper/` because the reproduced file
    was missing and `†` a value as printed in the paper; a caption note flags a partial run with the
    number of queries.
  - Every table also has a `_vs_paper.tex` twin whose cells read "this run (paper)".
- **Fig 5 never mixes sources.** All four evaluation-time files must come from one PostgreSQL run.
- **`results/authors_run_2026-09-24/`, `figures/authors_run_2026-09-24/`, `tables/authors_run_2026-09-24/`**
  (in git): a snapshot of our own reproduced outputs on the authors' host (the numbers quoted in this
  README and in `docs/REPRODUCIBILITY_NOTES.md`), kept so that a reviewer can diff a fresh run against
  it. It is a **composite of individually run steps** (2026-09-23/24), each run with the same command
  that `reproduce.sh` uses and with the code of this commit, except the cyclic SM run (Fig 2, SM column
  of Table 2), the pre-filtered sketches (Fig 3), the CorrBound-s sketch builds and the PostgreSQL run
  (Fig 5, Table 3), whose measurement code did not change.
  `results/authors_run_2026-09-24/logs/reproduce_core_20260924_144605.summary.tsv` is the step summary
  (estimated and measured time, status) of `./reproduce.sh --core` run as one command on a fresh clone
  of commit 838e268 with the changes of commit 927b583 applied (2026-09-24 14:46–16:00): 74 min, 39/39
  `ok`. Its estimates agree with the snapshot's in every file: 0 queries differ by more than 1%; max |Δlog2| ≤ 3.8e-13 for STATS, SM,
  Fig 3 and LpBound, and ≤ 9.4e-5 for the JOBlight tensor ranks, whose pickles were rebuilt from the
  fresh statistics. The timings of the individual steps are recorded in the result JSONs.
  - **The snapshot is read-only**: `reproduce.sh` refuses `--results-dir results/authors_run_*`. Its
    figures, tables and `COMPARISON.md` are regenerated from it with

    ```bash
    .venv/bin/python scripts/make_figures.py --source reproduced --results-dir results/authors_run_2026-09-24 --out figures/authors_run_2026-09-24 --figures 1,2,3,4,5
    .venv/bin/python scripts/make_tables.py --source reproduced --results-dir results/authors_run_2026-09-24 --out tables/authors_run_2026-09-24
    .venv/bin/python scripts/make_table_optimized.py --results-dir results/authors_run_2026-09-24 --out tables/authors_run_2026-09-24/table_optimized_vs_paper.tex
    .venv/bin/python scripts/compare_with_paper.py --results-dir results/authors_run_2026-09-24
    ```

    These commands write only the derived files (figures, tables, `COMPARISON.md`). Only `reproduce.sh`
    refuses the snapshot as `--results-dir`; of the other documented commands, `run_estimation_paper.py
    --print-only` reads it without changing it.
  - **Diff a run against the snapshot**:
    `.venv/bin/python scripts/compare_with_paper.py --results-dir results/quick --paper-dir results/authors_run_2026-09-24`
    writes `results/quick/COMPARISON_vs_authors_run_2026-09-24.md` (true cardinalities and competitors
    from `results/paper/`).
  - **Fig 5 and Table 3 of the snapshot** come from its PostgreSQL run of 2026-09-24 05:39–07:24
    (PostgreSQL 18.3), which injected what `--full` injects: the CorrBound-d and LpBound subquery
    estimates of the accuracy run (they agree with the snapshot's
    `accuracy_acyclic/joblight/subqueries/` files on all 696 subqueries to within 0.5%, max |Δlog2|
    0.0072). Its files are in `evaluation_time/joblight/` (the four per-query `*_evaluation_time.csv`
    with their `*_runs.csv`, `evaluation_run_info.json`, `q68_plans.json`), and `figures/authors_run_2026-09-24/fig5_*` and
    `tables/authors_run_2026-09-24/table3_*` are regenerated from them by the commands above. Its numbers
    are quoted in [Section 4](#fig-5-and-table-3-postgresql-end-to-end-runtime-sec-78-optional).

  `results/reproduced/`, `figures/*.pdf` and `tables/*.tex` are regenerated by the scripts and are not
  tracked.

---

## 4. Figure and table map

Estimation error = max(1, estimate) / max(1, true cardinality), as in Sec. 7.1 of the paper. Fig 2
plots estimate / true.

| paper item | Sec. | experiment script(s) | figure/table script → output | recomputed here | shipped from the paper (not re-run) | result on our host |
|---|---|---|---|---|---|---|
| **Fig 1** acyclic errors | 7.2 | `build_tensors.py`, `accuracy_acyclic_tensor`, `run_sketches.py` | `make_figures.py --figures 1` → `figures/fig1_accuracy_acyclic.pdf` | LpBound, CorrBound-d/-e/-s | SafeBound, UCISketch, Postgres, DBX, DuckDB, FactorJoin, BayesCard, DeepDB, TrueCard | LpBound identical; CorrBound-d/-e: STATS 146/146 queries within 1% of the paper's files, JOBlight 68/70; medians equal (JOBlight CorrBound-e 1.450 vs. 1.440); CorrBound-s (randomized sketches, seed 0): median error 1.75 / 9.23 (paper 1.67 / 6.37) |
| **Fig 2** cyclic SM errors | 7.3 | `run_cyclic.py` | `make_figures.py --figures 2` → `figures/fig2_accuracy_cyclic.pdf` | CorrBound-e, LpBound | DBX, DuckDB, Postgres, TrueCard | exact (400/400) |
| **Table 1** estimation time | 7.4 | `run_estimation_paper.py` (`export_lps.py`, `run_lp_timing.py`), accuracy run for GIP | `make_tables.py` → `tables/table1_estimation_time.tex` | GIP + LP of CorrBound-d/-e/-s (CorrBound-s with `--with-sketches`), LP of LpBound | SafeBound, UCISketch, FactorJoin, BayesCard, DeepDB | every CorrBound GIP and LP time below the paper's (GIP: kernel time of the native C kernels / NumPy kernel) |
| **Table 2** precompute time/space | 7.5 | `build_statistics.py`, `build_tensors.py`, `run_sketches.py`, `run_cyclic.py` | `make_tables.py` → `tables/table2_precompute_space.tex` | all CorrBound cells, LpBound time (all) and space (SM) | SafeBound, UCISketch, FactorJoin, BayesCard, DeepDB; LpBound space for JOBlight/STATS | CorrBound sizes match to 0.5%; CorrBound-d/-e time below the paper's; LpBound and CorrBound-s build times above it (DuckDB-bound) |
| **Fig 3** pre-filtered sketches | 7.6 | `run_sketches.py --prefiltered` | `make_figures.py --figures 3` → `figures/fig3_sketch_prefiltered.pdf` | CorrBound-s LP | UCISketch estimates and sketch inner products (outputs of third-party code) | exact |
| **Fig 4** rank sweep | 7.7 | `build_tensors.py`, `accuracy_acyclic_tensor --R all` | `make_figures.py --figures 4` → `figures/fig4_rank_sweep.pdf` | all 7 ranks, space, GIP time | TrueCard | sizes match (6/7 ranks to 0.01 MB); GIP labels 10–25x below the paper's; same trend |
| **Fig 5** PostgreSQL end-to-end | 7.8 | `run_postgres_evaluation.py` (optional) | `make_figures.py --figures 5` → `figures/fig5_postgres_evaluation.pdf` | all (on PG 18.3) | TrueCard subquery cardinalities (and LpBound's subquery estimates, if `--core`/`--full` has not recomputed them) | same picture: bucket medians 0.96–1.00 (CorrBound-d, LpBound) and 1.01–1.04 (Postgres; 1.40 on the >100 s query); PostgreSQL 18.3 instead of 13.14 |
| **Table 3** Q68 plans | 7.8 | `run_postgres_evaluation.py` (optional) | `make_tables.py` → `tables/table3_q68_plans.tex` | all (on PG 18.3) | – | 6/8 plans identical, both CorrBound-d plans among them; TrueCard < CorrBound-d < LpBound < Postgres (parallelism on: CorrBound-d equals TrueCard) |
| extra: optimized vs. paper Table 1 | – | `run_estimation_optimized.py` | `make_table_optimized.py` → `tables/table_optimized_vs_paper.tex` | all | – | optimized native path 0.89 / 0.94 ms per query (parse, fetch, corr, GIP, LP) vs. the paper's Table 1 GIP + LP of 9.22 / 4.53 ms: 10x / 4.8x faster, same estimates |
| extra: comparison report | – | – | `compare_with_paper.py` → `results/reproduced/COMPARISON.md` | – | – | every reproduced file vs. the paper's: estimates, GIP times, Tables 1–3, Fig 5 buckets |

**Why competitors are shipped and not re-run.** The competitor results in `results/paper/` are the
authors' original runs. They are not part of the workflow, for these reasons:
- SafeBound, UCISketch, FactorJoin, BayesCard and DeepDB are third-party systems with their own
  environments.
- The learned estimators need multi-hour model training (Table 2: FactorJoin 4,991 s, DeepDB 1,191 s,
  BayesCard 493 s on JOBlight).
- DBX is a commercial database system under a commercial license (anonymized in the paper); it cannot
  be redistributed.
- The built-in Postgres/DuckDB estimates are outputs of those systems.

They are inputs of the figures, not claims of this paper's contribution. Every file's origin is in
[`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md). The competitor runs used the
LpBound experimental framework (paper Sec. 7.1).

All commands below are run from the repository root with the project venv. `reproduce.sh` runs the
same scripts, with explicit `--results-dir` and `--tensor-dir` arguments;
`./reproduce.sh --core --dry-run` prints its exact commands.

### Fig 1: estimation errors for acyclic queries (Sec. 7.2)

**What it shows.** Boxplots of the estimation error on the 70 JOBlight and 146 STATS queries for:
- LpBound, SafeBound;
- CorrBound-d (tensor rank R = 250k for JOBlight, 15k for STATS);
- CorrBound-s (5x4096 / 5x512 sketches);
- CorrBound-e (exact degree vectors = R 9,000,000);
- UCISketch (5x100k; its negative estimates are set to 1);
- Postgres, DBX, DuckDB, FactorJoin, BayesCard and DeepDB (the last two JOBlight only).

**Commands and runtime**

```bash
.venv/bin/python scripts/build_statistics.py --benchmark stats joblight --in-place                        # fresh machine only: statistics tables in the DuckDB DBs, ~2.5 min (writes results/reproduced/precompute/<b>/statistics_time.json)
.venv/bin/python scripts/build_tensors.py --benchmark stats joblight                                      # pickles: 1.7 + 8.2 min
.venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark stats --R all --lpbound     # ~3.5 min
.venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark joblight --R all --lpbound  # ~3.5 min
scripts/setup_sketches.sh && .venv/bin/python scripts/run_sketches.py                                     # CorrBound-s (optional deps): ~2 + 5 min
.venv/bin/python scripts/make_figures.py --source reproduced --figures 1                                  # ~7 s
```

- `--R d e` is enough for Fig 1; `--R all` also produces the Fig 4 inputs.
- These commands write to `results/reproduced/` (the default `--results-dir`). A hand-run subset or smoke
  test should pass `--results-dir results/quick` (or another directory), because `./reproduce.sh
  --figures-only` regenerates the figures and tables of `results/reproduced/` as soon as it holds any file.
- `scripts/setup_data.sh` builds only the base tables of the DuckDB databases. The statistics tables
  (`norms`, `*_mcv`, `*_histogram`, `corr_norms`) come from `build_statistics.py --in-place`;
  `reproduce.sh` runs it when they are missing.
- Rebuild the tensor pickles after every statistics rebuild
  ([notes §2](docs/REPRODUCIBILITY_NOTES.md#2-build-order-and-tensor-configuration)).
- **Tensor configuration.** CorrBound-d/-e use the paper's configuration (`corrbound.tensor.tensor`,
  default `all`): for each join column of a relation, the degree vectors conditioned on each of the
  relation's predicates (the MCV row of an equality, the histogram-bucket row of a range) and the
  unconstrained degree vector are candidates, and every 2- to 5-way generalized inner product is the
  minimum over all candidate combinations. The native C path implements the same rule.

**Inputs → output**
- Our estimators, from `results/reproduced/accuracy_acyclic/<bench>/`: `lpbound_<bench>.csv`,
  `corrbound_d_<bench>_R{250000|15000}.csv`, `corrbound_e_<bench>.csv`,
  `corrbound_s_<bench>_r5_c{4096|512}.csv`.
- Competitors and true cardinalities, from `results/paper/accuracy_acyclic/<bench>/`:
  `{safebound,postgres,dbx,duckdb,factorjoin,bayescard,deepdb,truecardinality}_<bench>.csv` and
  `ucisketch_<bench>_r5_c100000.csv`.
- Output: `figures/fig1_accuracy_acyclic.{pdf,png}`.

**Result on our host**
- **LpBound**: identical to the paper's files. Max |Δlog2| is 2.8e-14 on JOBlight and 1.4e-14 on
  STATS, with DuckDB 1.3.2.
- **CorrBound-d / -e** reproduce the files the paper's Fig 1 was drawn from. Queries whose estimate
  differs from the paper's by more than 1%, max |Δlog2| and median error (ours / paper):

  | benchmark, rank | differ > 1% | max \|Δlog2\| | median error |
  |---|---|---|---|
  | JOBlight R=250k (CorrBound-d) | 2/70 (Q68, Q69) | 0.085 | 2.649 / 2.649 |
  | JOBlight R=9M (CorrBound-e) | 2/70 (Q68, Q69) | 0.96 | 1.450 / 1.440 |
  | STATS R=15k (CorrBound-d) | 0/146 | 7.9e-4 | 5.088 / 5.088 |
  | STATS R=9M (CorrBound-e) | 0/146 | 1.4e-14 | 2.108 / 2.108 |

  The other STATS ranks of the paper's result files are reproduced as well: 0/146 queries differ by more
  than 1% at R = 5k, 10k, 20k and 25k, and 1/146 at R = 30k (Q23, +2.1%); see
  [notes §3](docs/REPRODUCIBILITY_NOTES.md#3-fig-1-acyclic-estimates).
- **CorrBound-s** uses randomized Fast-AMS hash seeds, so its per-query estimates depend on the seed.
  This package uses `--seed 0`, which is bit-identical across runs (a `--quick` run gives the
  snapshot's seed-0 estimates exactly).
  - Median error on JOBlight: 1.75 (seeds 0–4: 1.37–1.86) vs. the paper's 1.67, inside our seed range.
  - Median error on STATS: 9.23 (seeds 0–4: 6.43–9.23) vs. the paper's 6.37, just below our seed
    range; our seed-0 median lies inside the paper's IQR (1.91–56.9).
  - Per query, our differences to the paper are about as large as the differences between two of
    our seeds ([`docs/SKETCHES.md`](docs/SKETCHES.md)).

### Fig 2: estimation errors for cyclic queries (Sec. 7.3)

**What it shows.** The 400 subgraph-matching (SM) queries on DBLP, grouped by the number of edge
relations (11–28). Estimators: CorrBound-e (equal to CorrBound-d here, because nothing is
compressed), LpBound, DBX, DuckDB and Postgres. Error = estimate / true.

**Commands and runtime** (both modes need the LpFlow extension of `scripts/build_cpp.sh`, which the LP
builder imports; without it `run_cyclic.py` stops with that hint before the SM precompute)

```bash
.venv/bin/python scripts/run_cyclic.py --mode corrbound_e --recompute-stats   # SM statistics + 400 LPs (GLOP): 10.4 min
.venv/bin/python scripts/run_cyclic.py --mode lpbound                         # LpFlow flow bound (the paper's LpBound setting): 1.8 min (+ ~100 s if run first: it then computes the SM statistics)
.venv/bin/python scripts/make_figures.py --source reproduced --figures 2      # ~2 s
```

**Inputs → output**
- Inputs: `data/datasets/dblp/*.csv` and `benchmarks/workloads/subgraph_matching/dblp/*.sql`.
- `run_cyclic.py` writes `results/reproduced/accuracy_cyclic/{corrbound_e,lpbound}_dblp.csv` and
  `results/reproduced/precompute/sm/{statistics_time,sizes}.json`.
- Shipped inputs: `results/paper/accuracy_cyclic/{dbx,duckdb,postgres,truecardinality}_dblp.csv`.
- Output: `figures/fig2_accuracy_cyclic.{pdf,png}`.

**Result on our host: exact.**
- 400/400 queries are within 1e-9 relative of the paper's files. Max |Δlog2| is 5.0e-13 for
  CorrBound-e and 2.4e-10 for LpBound.
- Median errors are 6.23 and 65.35, the paper's numbers.
- The regenerated SM statistics equal the authors' files. The LpBound statistics are value-identical,
  the degree-vector matrix has 0 differing entries, and the correlation norms agree to 2.6e-14.

### Table 1: estimation time (Sec. 7.4)

**What it shows.** Mean wall-clock time (ms) to estimate a query and all its connected subqueries.
- For the CorrBound variants, a cell reads "GIP + LP":
  - GIP is the time of the generalized inner products of the query and all its connected subqueries,
    and only that (kernel time: no SQL parsing, statistics or predicate-id lookups, result assembly or
    Python). CorrBound-d/-e: the native C kernels of `src/corrbound/native` (`libcorrnative.so`), 8
    OpenMP threads; CorrBound-s: a NumPy batch kernel, 1 thread. Per query, the fastest of 10 warm
    calls; the table shows the mean over the queries. Every value is checked against the Python
    implementation, which computes the estimates (3- to 5-way values identical, 2-way values within
    1.8e-6 relative; CorrBound-s: 0 joins differ).
  - LP is the time to build and solve the LPs of all subqueries of a query, solved in parallel by
    the C++ HiGHS runner.
- LpBound's row is the LP part only.

**Commands and runtime**

```bash
.venv/bin/python scripts/run_estimation_paper.py            # both benchmarks x {lpbound, corrbound_d, corrbound_e}; ~40 min from scratch
#   (a) GIP timing: reuses gip_time_*.json of the accuracy run (runs accuracy_acyclic_tensor if missing);
#       the accuracy run times the GIP of every rank right after computing its estimates
#       (--gip-threads 8, --gip-n-best 10; a 1-thread pass is stored as well)
#   (b) LP export, per benchmark B and variant V:
.venv/bin/python scripts/export_lps.py --benchmark stats --variant corrbound_d      # 9-10.5 min per STATS variant, 2.6-4.7 min per JOBlight variant
#   (c) C++ HiGHS timing (all subqueries of a query in parallel, 24 threads, median of 10 runs x 3 invocations):
.venv/bin/python scripts/run_lp_timing.py --benchmark stats --variant corrbound_d   # 22-26 s STATS, 7-9 s JOBlight
.venv/bin/python scripts/run_sketches.py                                           # CorrBound-s estimates + GIP (optional deps, scripts/setup_sketches.sh); ~5 min (--reuse-sketches: ~50 s)
.venv/bin/python scripts/export_lps.py --benchmark stats --variant corrbound_s      # CorrBound-s's own LPs, from those sketches: ~9 min STATS, ~2 min JOBlight
.venv/bin/python scripts/run_lp_timing.py --benchmark stats --variant corrbound_s  # 20-60 s
.venv/bin/python scripts/run_estimation_paper.py --print-only                      # prints the Table 1 lines, refreshes the summaries (< 1 s)
.venv/bin/python scripts/make_tables.py --source reproduced                        # tables/table1_estimation_time{,_vs_paper}.tex (< 1 s)
```

**Inputs → output**
- Inputs, under `results/reproduced/`:
  - `accuracy_acyclic/<bench>/gip_time_corrbound_{d,s}_*.json` (keys `implementation`, `timed_scope`,
    `threads`, `n_best`, `parity`, `single_thread`, and the Python implementation's own time under
    `python_paper_path` / `python_torch_path`);
  - `estimation_time/<bench>/lp_<variant>_<bench>_{parallel,sequential}.csv`;
  - `estimation_time/<bench>/summary_<bench>.json`.
- The LP JSON format is specified in [`docs/LP_JSON_FORMAT.md`](docs/LP_JSON_FORMAT.md). Every exported
  LP is re-solved and checked against the Python optimum; 0 failures.
- Output: `tables/table1_estimation_time.tex`.
- Method and all numbers: [`docs/ESTIMATION_TIME.md`](docs/ESTIMATION_TIME.md).

**Result on our host** (ms, this run (paper); 2026-09-24, load 1.3–3.0 during the GIP passes):

| | JOBlight | STATS |
|---|---|---|
| LpBound | 0.23 (1.5) | 0.34 (1.6) |
| CorrBound-d | 0.54 + 0.29 (8.48 + 0.74) | 0.14 + 0.49 (3.57 + 0.96) |
| CorrBound-s | 0.52 + 0.27 (1.9 + 0.74) | 0.11 + 0.39 (1.08 + 0.94) |
| CorrBound-e | 5.63 + 0.27 (59.13 + 0.75) | 0.53 + 0.46 (5.97 + 0.96) |

- **Every GIP and LP time is below the paper's.** With 1 thread, the CorrBound-d/-e GIP takes 3.70 /
  35.9 ms (JOBlight) and 0.69 / 3.62 ms (STATS), still below the paper's.
- **The LP part** uses the same HiGHS 1.7.2 as the paper, in a runner that keeps one warm HiGHS
  instance per thread and excludes JSON parsing.
- **LpBound**: the paper values (1.5 / 1.6 ms) are the values printed in the paper. With the runner of
  this package, LpBound's LPs take 0.23 / 0.34 ms (mean rows 37 / 47; CorrBound-d: 41 / 81).
- **CorrBound-s LP** is the time of its own LPs (seed-0 sketches, no join-correlation rows, only
  2-/3-way inner-product rows). On STATS they are smaller than CorrBound-d's (51 vs. 81 rows on
  average) and faster (0.39 vs. 0.49 ms); on JOBlight, where CorrBound-d has no correlation-norm rows,
  the two are almost the same (0.27 vs. 0.29 ms). A run without `--with-sketches` shows CorrBound-d's
  LP time in this cell as a placeholder, flagged in the caption
  ([notes §5](docs/REPRODUCIBILITY_NOTES.md#5-table-1-and-fig-4-timing)).
- The competitor rows are the paper's numbers.

Details: [notes §5](docs/REPRODUCIBILITY_NOTES.md#5-table-1-and-fig-4-timing).

### Table 2: precompute time and space (Sec. 7.5)

**What it shows.** The time (s) to compute the statistics and the extra space (MB) to store them,
per estimator, for JOBlight, STATS and SM. The CorrBound numbers come on top of LpBound's.

**What the CorrBound-d/-e time covers** ([`docs/PRECOMPUTE.md`](docs/PRECOMPUTE.md)): the processing of
the degree vectors after they have been extracted from DuckDB, i.e. the greedy rank truncation of the
k-way degree vectors with the Hölder supplements (for rank R; R = 9M for CorrBound-e) plus the 2-way
SVD (`corrbound_d_precompute_s` / `corrbound_e_precompute_s` in `tensor_time.json`). The DuckDB
degree-vector extraction is reported separately (`duckdb_extraction_s`: JOBlight 365 s, STATS 81 s)
and is not part of the table, nor are the pickle writes.

**Commands and runtime**

```bash
.venv/bin/python scripts/build_statistics.py --benchmark stats joblight      # LpBound time (lp-norm statistics) + corr norms: ~2.5 min per pass (timed on a DB copy; --in-place on a fresh machine; --repeat N)
.venv/bin/python scripts/build_tensors.py --benchmark stats joblight         # CorrBound-d/-e time + space: 1.7 + 8.2 min (--repeat 2: timed steps best of 2)
.venv/bin/python scripts/run_sketches.py                                     # CorrBound-s time + space (optional deps): ~5 min
.venv/bin/python scripts/run_cyclic.py --mode corrbound_e --recompute-stats  # SM column (median of 3 timed passes)
.venv/bin/python scripts/make_tables.py --source reproduced                  # tables/table2_precompute_space{,_vs_paper}.tex
```

**Inputs → output**
- Inputs: `results/reproduced/precompute/<bench>/` holds `statistics_time.json`, `tensor_time.json`,
  `sizes.json`, `sketch_time_r5_c<cols>.json` and `sketch_sizes_r5_c<cols>.json`.
- `results/reproduced/precompute/sm/` holds `statistics_time.json` and `sizes.json`.
- Output: `tables/table2_precompute_space.tex`.

**Result on our host** (this run (paper)):

| | JOBlight time / space | STATS time / space | SM time / space |
|---|---|---|---|
| LpBound | 23.38 (12.88) / – (1.25 †) | 37.65 (27.84) / – (4.76 †) | 14.04 (10.74) / 0.33 (0.34) |
| CorrBound-d | **69.50 (155.71)** / **132.33 (132.33)** | **12.19 (24.81)** / **85.09 (85.48)** | 19.08 (19.73) / **7.28 (7.28)** |
| CorrBound-s | 85.62 (64.10) / **57.24 (57.24)** | 105.08 (90.38) / **71.44 (71.41)** | same as CorrBound-d |
| CorrBound-e | **69.26 (122.69)** / **555.51 (555.50)** | **12.08 (19.98)** / **155.72 (155.72)** | same as CorrBound-d |

- **CorrBound-d/-e time is below the paper's** on both benchmarks (best of 2 runs, 12 BLAS threads,
  load 4–6; other runs of the same code: JOBlight 69–79 s, STATS 11–12 s). JOBlight: decomposition
  5.5 s + SVD 64.0 s; STATS: 0.9 s + 11.3 s. The 2-way SVD dominates; it is memory-bandwidth bound.
- **The CorrBound space matches the paper to 0.5% or better.** The pickles use the paper's 2-way SVD
  ranks. JOBlight/STATS space is in MB of 2^20 bytes, SM space in MB of 10^6 bytes. The SM LpBound
  statistics file has the same size as the authors' file (334,918 B = 0.3349 MB, shown as 0.33).
- **LpBound's statistics build** takes longer here: it is bound by DuckDB 1.3.2 on our host (the paper
  used DuckDB 0.10.1), and DuckDB's thread and memory settings did not change it (STATS 36.6–37.9 s).
- **CorrBound-s**: single sketch builds at load ~10–15, dominated by DuckDB group-by queries.
- **LpBound's space** for JOBlight and STATS is not re-measured; the cells show the paper's number (†).
- Details: [notes §6](docs/REPRODUCIBILITY_NOTES.md#6-table-2-precompute-time-and-space).

### Fig 3: CorrBound-s vs. UCISketch on pre-filtered inputs (Sec. 7.6)

**What it shows.** STATS with the input relations already filtered by the query predicates (the
default setting of UCISketch). Estimation errors of CorrBound-s (5x10k) and UCISketch (5x10k, 5x100k,
5x1M), grouped by the number of joined relations (2–7; 6/32/50/28/26/4 queries).

**Commands and runtime**

```bash
.venv/bin/python scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000   # 108 s; needs no torch (--bins 10000 alone: ~30 s)
.venv/bin/python scripts/make_figures.py --source reproduced --figures 3
```

**Inputs → output**
- Inputs: `output/uci_sketches_precomputed/stats_{sub_,}bin_<bins>_medians_5.csv` (shipped).
- `run_sketches.py` writes
  `results/reproduced/sketch_prefiltered/stats/{corrbound_s,ucisketch}_stats_r5_c<bins>.csv`.
- Output: `figures/fig3_sketch_prefiltered.{pdf,png}`.

**Recomputed vs. shipped**
- Recomputed: the CorrBound LP for all 146 queries.
- Shipped: the per-subquery sketch inner products on the filtered relations, which enter this LP as
  constraints, and UCISketch's own estimates. Both are outputs of UCISketch's code, which the authors
  ran and which is not re-run here (third-party code, see [Section 7](#7-items-not-in-the-workflow)).

**Result on our host: exact.**
- Max |Δlog2| over 146 queries is below 1e-13 for all four sizes (LP round-off; the last bits vary from
  run to run, e.g. 8.5e-14 / 7.1e-15 for 1k / 10k bins in the snapshot and 9.6e-14 / 1.4e-14 in a fresh clone).
- The UCISketch files are identical.
- The figure applies max(1, ·), so UCISketch's negative estimates are drawn at 1.

### Fig 4: CorrBound-d for different compression levels (Sec. 7.7)

**What it shows.** JOBlight CorrBound-d errors for 7 tensor ranks: R = 50k, 100k, 250k, 500k, 750k,
1M and 9M, i.e. 1.98% … 100% of the 2,528,312 rank-1 tensors. The labels below the axis give the
space (MB) and the mean GIP time (ms).

**Commands and runtime**

```bash
.venv/bin/python scripts/build_tensors.py --benchmark joblight                                   # all 7 ranks: 8.2 min, peak RAM 7.9 GB
.venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark joblight --R all  # ~3 min (estimates + GIP timing)
.venv/bin/python scripts/make_figures.py --source reproduced --figures 4
```

**Inputs → output**
- Inputs, under `results/reproduced/`: `accuracy_acyclic/joblight/corrbound_d_joblight_R<R>.csv`,
  `gip_time_corrbound_d_joblight_R<R>.json` and `precompute/joblight/sizes.json`.
- Output: `figures/fig4_rank_sweep.{pdf,png}`.
- Errors are floored at 1 for the plot.

**Result on our host:**

| R | 50k | 100k | 250k | 500k | 750k | 1M | 9M |
|---|---|---|---|---|---|---|---|
| median error, ours | 2.817 | 2.740 | 2.649 | 2.556 | 2.163 | 2.050 | 1.450 |
| space (MB = 2^20 bytes), ours (paper) | 69.41 (66.41) | 87.21 (87.21) | 132.33 (132.33) | 196.68 (196.68) | 254.47 (254.46) | 308.14 (308.14) | 555.51 (555.50) |
| GIP (ms), ours (paper) | 0.13 (3.2) | 0.24 (4.57) | 0.54 (8.48) | 1.09 (14.57) | 1.70 (20.6) | 2.28 (26.2) | 5.63 (59.13) |

- The error falls as the rank grows, as in the paper.
- The GIP labels are the kernel times of Table 1 (native C kernels, 8 threads, best of 10); with 1 thread
  they are 0.77 … 35.9 ms.
- See [notes §4](docs/REPRODUCIBILITY_NOTES.md#4-fig-4-rank-sweep).

### Fig 5 and Table 3: PostgreSQL end-to-end runtime (Sec. 7.8), optional

**What they show.**
- **Fig 5**: PostgreSQL's evaluation time for the 70 JOBlight queries relative to the time with true
  cardinalities. The estimates of all connected subqueries from CorrBound-d, LpBound or PostgreSQL
  itself are injected with pg_hint_plan, with parallelism on. The queries are grouped by their
  TrueCard runtime.
- **Table 3**: the plans (join order and join operators) and execution times of JOBlight-Q68 under
  the four estimators, with parallelism off and on.

**`--source paper`.** `results/paper/` holds the PostgreSQL 13.14 times of TrueCard, LpBound and
Postgres; the CorrBound-d times and the Q68 plans are produced by the optional PostgreSQL experiment.
With `--source paper`:
- Fig 5 is skipped with a message;
- Table 3 shows the paper's rows as printed (†).

The experiment needs a PostgreSQL server with pg_hint_plan and the IMDB database. Use Docker
(`docker/postgres/`: PostgreSQL 13 and pg_hint_plan 1.3.11 for PG13, the paper's configuration) or
any PostgreSQL ≥ 13 with pg_hint_plan. See [`docs/POSTGRES.md`](docs/POSTGRES.md).

**Commands and runtime**

```bash
export PGHOST=localhost PGPORT=5433 PGUSER=postgres PGPASSWORD=corrbound PGDATABASE=imdblight   # the Docker service's defaults
.venv/bin/python scripts/run_postgres_evaluation.py --quick          # 7 queries, 1 run, Q68 plans: 57 s
.venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3     # Fig 5 + Table 3: 1 h 45 min on our host (resumable)
.venv/bin/python scripts/make_figures.py --source reproduced --figures 5
.venv/bin/python scripts/make_tables.py --source reproduced
```

**Inputs → output**
- CorrBound-d's and LpBound's subquery estimates come from
  `results/reproduced/accuracy_acyclic/joblight/subqueries/{corrbound_d_joblight_R250000,lpbound_joblight}_subqueries.csv`
  if these files exist (`--core` and `--full` write them in the `accuracy_subq_joblight` step).
  Otherwise the script computes CorrBound-d's with the Python path (25–35 s) and takes LpBound's from
  `results/paper/accuracy_acyclic/joblight/subqueries/`. TrueCard always comes from that directory
  ([notes §7](docs/REPRODUCIBILITY_NOTES.md#7-fig-5-and-table-3-postgresql)).
- `--what summary` prints the bucket medians below from these files, without a
  database: `.venv/bin/python scripts/run_postgres_evaluation.py --what summary --results-dir results/authors_run_2026-09-24`.
- The script writes `results/reproduced/evaluation_time/joblight/{truecardinality,corrbound_d,lpbound,postgres}_evaluation_time.csv`,
  `q68_plans.json` and `evaluation_run_info.json`.
- Outputs: `figures/fig5_postgres_evaluation.{pdf,png}` and `tables/table3_q68_plans.tex`.

**Result on our host** (PostgreSQL **18.3** + pg_hint_plan 1.8.0; the paper used 13.14): the snapshot's
run of 2026-09-24 05:39–07:24 (load 11–15 at the run boundaries; 840 timed executions, all `ok`; files
in `results/authors_run_2026-09-24/evaluation_time/joblight/`, see
[Where results go](#where-results-go-resultspaper-vs-resultsreproduced)). It injected what `--full`
injects: the CorrBound-d and LpBound subquery estimates of the accuracy run (equal to the snapshot's
`accuracy_acyclic/joblight/subqueries/` within 0.5%).
- **Fig 5**: median time relative to TrueCard per bucket (≤0.1 s, (0.1, 1], (1, 10], (10, 100], >100 s;
  buckets from this run's TrueCard, n = 13/18/33/5/1):

  | estimator | medians |
  |---|---|
  | CorrBound-d | 0.96 / 1.00 / 1.00 / 0.98 / 0.98 |
  | LpBound | 1.00 / 1.00 / 1.00 / 0.97 / 0.96 |
  | Postgres | 1.03 / 1.01 / 1.01 / 1.04 / 1.40 |

  The shipped PostgreSQL 13 file gives 1.33 for Postgres on the >100 s query. All three estimators
  stay close to TrueCard in most buckets, as in the paper; Postgres' own estimates are the slowest on
  the >100 s query.
  TrueCard's run-to-run variation on our shared host has a median coefficient of variation of 6.6%
  (90th percentile 27%), so single queries are noisy; the bucket medians are the robust part.
- **Table 3**: 6 of 8 plans are identical to the paper's, including both CorrBound-d rows (the injected
  `MK ⋈ T` estimate is 339, true 199).
  - LpBound differs: PostgreSQL 18 joins `mi` before `ci` and, with parallelism on, parallelizes the
    lower joins.
  - Times, off / on: TrueCard 0.309 / 0.297 s (paper 0.186 / 0.194), CorrBound-d 0.601 / 0.297 (0.409 /
    0.459), LpBound 1.150 / 0.717 (0.759 / 0.675), Postgres 6.690 / 4.868 (4.291 / 4.268). The ranking
    TrueCard < CorrBound-d < LpBound < Postgres holds with parallelism off; with parallelism on,
    CorrBound-d equals TrueCard (0.297 s) and stays ahead of LpBound and Postgres.

### Extra: optimized vs. paper Table 1 (`tables/table_optimized_vs_paper.tex`)

Not a paper item. It puts the per-query time of the optimized native path next to the paper's
Table 1 and this package's Table 1 (CorrBound-d); see [Section 5](#5-optimized-native-path).

```bash
.venv/bin/python scripts/run_estimation_optimized.py --benchmark joblight --threads 8   # 70 queries, 21 s
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats --threads 8      # 146 queries, 60 s
.venv/bin/python scripts/make_table_optimized.py --check-compile                        # < 1 s
```

The script writes `results/reproduced/estimation_time_optimized/<bench>/{per_query.csv,summary.json,lp_corrbound_d_<bench>_parallel.csv}`.
- It needs the LP JSONs of `export_lps.py --variant corrbound_d` (if only the `--quick` export exists,
  it uses that one, for its 3 queries). The native library and blobs are built automatically.
- With `--quick` or `--queries` and no `--results-dir` it writes `results/quick/`. A partial run refuses
  to overwrite the `summary.json` of a run over all queries (`--force` overrides); partial runs replace
  each other.
- The first run also builds `libcorrnative.so` and the native blobs if they are missing (STATS `--quick`:
  ~11 s instead of ~4 s).
- It checks the native estimates against the Python path in the same run, and against
  `accuracy_acyclic/<bench>/corrbound_d_<bench>_R<R>.csv` of the results directory (the paper's Fig 1
  file if the accuracy run is missing).

### Extra: `results/reproduced/COMPARISON.md`

Run `.venv/bin/python scripts/compare_with_paper.py` (~1 s). It compares every reproduced file with
its counterpart in `results/paper/`:
- number of queries, median errors, max |Δlog2|, and the number of queries that differ by more than 1%
- GIP means, with the timing method;
- Table 1 and Table 2 side by side;
- the PostgreSQL buckets and Table 3;
- the optimized-path summaries.

`reproduce.sh` runs it last. It is the quickest way to check a reproduction against the paper.

---

## 5. Optimized native path

The paper's Table 1 reports the GIP and LP times of the **Python implementation** (the "Python
path"), which also computes this package's estimates:
1. `sqlparse` SQL parsing;
2. ℓp-norm statistics fetched from DuckDB with point queries;
3. the GIP computed with NumPy/SciPy;
4. the LP (timed with the C++ HiGHS runner).

[`scripts/run_estimation_paper.py`](scripts/run_estimation_paper.py) produces this package's Table 1
from these estimates; its GIP column is the kernel time of the same generalized inner products
(Section 4).

The package also ships a **much faster native C implementation** of the steps before the LP:
parsing, statistics/MCV/histogram lookup and GIP, all in one C call (`src/corrbound/native/`). It was
ported from the authors' follow-up work and generalized to JOBlight and STATS; it implements the same
tensor configuration as the Python path. Run it with
[`scripts/run_estimation_optimized.py`](scripts/run_estimation_optimized.py).
- **Same estimates.** Across all 70 + 146 queries, the native path matches the Python path to a max
  relative difference of 1.3e-7 (JOBlight) and 9.8e-8 (STATS). 0 queries differ by more than 1e-6.
  - The statistics and predicate ids are bit-identical, and so are the 3- to 5-way inner products
    (1,714 / 11,021 values on JOBlight / STATS; the native code evaluates each distinct candidate
    combination once).
  - The only difference is in the 2-way SVD dot products. The Python path computes them as float32
    BLAS dots; the native code accumulates the same float32 values in float64 (equal to the Python
    candidates evaluated in float64 within 1.1e-15).
    `.venv/bin/python -m corrbound.native.parity_check --benchmark stats --threads 8` (and `--benchmark
    joblight`) proves per query that this is the only source: it prints `-> PASS (117/146 estimates within
    1e-09 log2-rel; 29 differ only through the float32 2-way dots)` for STATS (~16 s; JOBlight: 43/70 and
    27, ~7 s) and writes
    `results/reproduced/estimation_time_optimized/<bench>/parity_<bench>_R<R>.json` and
    `parity_<bench>_R<R>_per_query.csv` there (`--out-dir` changes the directory; for a hand-run smoke test
    use e.g. `--out-dir results/quick/estimation_time_optimized/stats`).
- **The LP part is identical in both paths**: the same exported LPs and the same C++ HiGHS runner.
  The native code has no LP builder of its own.

Mean ms per query of CorrBound-d (`tables/table_optimized_vs_paper.tex`). The optimized path was
measured in one run with 8 threads at load average 1.4–1.7 (2026-09-24): native best-of-5, the LP the
median of 10 runs, minimum over 3 invocations:

| | parse | fetch | corr | GIP | LP | GIP+LP | **total** |
|---|---|---|---|---|---|---|---|
| JOBlight, paper (Table 1) | – | – | – | 8.48 | 0.74 | 9.22 | – |
| JOBlight, reproduced (Table 1 method) | – | – | – | 0.54 | 0.29 | 0.82 | – |
| JOBlight, optimized native path | 0.0074 | 0.0080 | 0.0014 | 0.55 | 0.32 | 0.87 | **0.89** |
| STATS, paper (Table 1) | – | – | – | 3.57 | 0.96 | 4.53 | – |
| STATS, reproduced (Table 1 method) | – | – | – | 0.14 | 0.49 | 0.63 | – |
| STATS, optimized native path | 0.010 | 0.012 | 0.048 | 0.14 | 0.72 | 0.86 | **0.94** |

- **The paper reports the slower pipeline; the optimized native pipeline is faster and gives the same
  estimates.** Its full per-query time (parse, fetch, corr, GIP and LP: 0.89 / 0.94 ms) is 10x / 4.8x
  below the paper's Table 1 GIP + LP (9.22 / 4.53 ms); on GIP + LP alone the factor is 11x / 5.2x.
- The "reproduced (Table 1 method)" rows are the cells of this package's Table 1: the kernel time of
  the same native C kernels (8 threads, fastest of 10 warm calls per query) and the LP with 24 threads.
  The optimized path's GIP + LP (0.87 / 0.86 ms; LP with 8 threads, another invocation) is at the same
  level; its total adds parse, fetch and corr.
- **The optimized total is not the cost of one end-to-end estimate.** It adds separately timed parts:
  the best native parse + fetch + GIP call, the corr-norm lookup and the C++ LP time. It excludes two
  steps that still run in Python: parsing the query into a JoinGraph with sqlparse (3.1 / 4.4 ms per
  query on JOBlight / STATS), which the corr-norm lookup and the LP construction need, and building the
  LP (the timed LPs are the JSON exports of the Python path; the native code has no LP builder).
  `summary.json` records the Python parse as `python_joingraph_parse_for_lp_ms` (per query:
  `py_parse_for_lp_us` in `per_query.csv`).
- `summary.json` also records `paper_path_measured`: the Python implementation's wall time including
  Python overhead, per step (best-of-3 per query, same run). It is not a row of the table.

**One ad-hoc query.** This prints the estimate and the per-step timings of both paths, and writes no
files (2–6 s; on a loaded host a native GIP call occasionally takes ~20 ms instead of ~0.1 ms):

```bash
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats --threads 8 \
  --sql "SELECT COUNT(*) FROM badges as b, users as u, posts as p WHERE b.UserId = u.Id AND p.OwnerUserId = u.Id AND u.UpVotes>=10 AND p.Score>=5;"
# -> estimate (optimized native path): 3.72836e+06 ... rel diff native vs Python path 4.66e-08
```

Oversubscribed OpenMP slows the native kernels and the LP runner by 10–100x. On a shared machine,
pass an explicit `--threads`; the script's default `auto` uses half of the idle hardware threads (`reproduce.sh` passes min(8, nproc/2)). For the
design, parity, blobs, Python API and limits, see
[`docs/OPTIMIZED_PIPELINE.md`](docs/OPTIMIZED_PIPELINE.md).

---

## 6. Known differences and caveats

The long form, per figure and table, is in
[`docs/REPRODUCIBILITY_NOTES.md`](docs/REPRODUCIBILITY_NOTES.md).

- **DuckDB 1.3.2 instead of 0.10.1.** The LpBound estimates are identical (max |Δlog2| 2.8e-14).
  LpBound's statistics build (Table 2) is slower on our host.
- **Tensor configuration** ([notes §2](docs/REPRODUCIBILITY_NOTES.md#2-build-order-and-tensor-configuration)):
  - histogram buckets use an inclusive lower bound (`>=`) in `tensor/db_stats.py`, as the norms and
    `db_joblight.py` do (changed from `>`);
  - the 2-way SVD ranks are the paper's (JOBlight 1000; STATS users 1000, posts 1500; previously a
    fixed 1500); they give the paper's space numbers.
- **Accuracy.** STATS CorrBound-d/-e match the paper's files at all 7 ranks (at most 1 of 146 queries
  differs by more than 1%); JOBlight at R=250k and R=9M on 68 of 70 queries.
- **Table 1 timing method.** The GIP is timed as kernel time (native C kernels for CorrBound-d/-e, a
  NumPy batch kernel for CorrBound-s; fastest of 10 warm calls per query); the LP with the C++ HiGHS
  runner. All CorrBound times are below the paper's.
- **Table 2 precompute definition.** CorrBound-d/-e: decomposition of the extracted degree vectors + 2-way
  SVD, without the DuckDB extraction (reported separately); below the paper's. LpBound's and CorrBound-s's
  build times are longer on our host (DuckDB-bound). The space matches.
- **LpBound's Table 1 numbers** (1.5 / 1.6 ms) are the values printed in the paper; this package times
  LpBound's LPs with its own runner (0.23 / 0.34 ms).
- **PostgreSQL 18.3 instead of 13.14** on our host (Fig 5, Table 3). The Docker service provides
  PostgreSQL 13 + pg_hint_plan ([`docs/DOCKER.md`](docs/DOCKER.md); validated statically, not run). The picture is the paper's; LpBound's two Q68 plans differ (Section 4, Fig 5).
- **CorrBound-s uses randomized sketches.** Its per-query estimates depend on the hash seed; the
  median errors are in Fig 1 (JOBlight 1.75 vs. 1.67, STATS 9.23 vs. 6.37). Seed 0 is deterministic.
  Fig 3 is deterministic and matches exactly.
- **Docker** was validated statically ([`docs/DOCKER.md`](docs/DOCKER.md)); the images were not built
  on our host.
- **`--full`** = `--core` plus the CorrBound-s and PostgreSQL steps. `--figures-only`, `--quick` and `--core` ran end to end
  (`./reproduce.sh --core` on a fresh clone: 74 min, all 39 steps `ok`, estimates equal to the
  snapshot's within 1% on every query; step summary:
  `results/authors_run_2026-09-24/logs/reproduce_core_20260924_144605.summary.tsv`).
  The extra steps of `--full`
  (CorrBound-s, PostgreSQL) ran individually with the same commands; the `--full` total is the sum of
  the measured step times.
- **Timings come from a shared machine.** We report best-of-N and medians, record the load in every
  timing JSON, and flag saturated runs (`summary.json: "saturated"`).

---

## 7. Items not in the workflow

The SIGMOD ARI guidelines ask for an explanation of every result that the scripts do not recompute.
None of the following is needed for the paper's core thesis: CorrBound's accuracy vs. LpBound,
and CorrBound's cost relative to LpBound. All CorrBound and LpBound numbers are recomputed, except
LpBound's Table 2 space for JOBlight and STATS (last row). The LpBound subquery estimates that Fig 5
injects are recomputed by `--core`/`--full`; the shipped file is only a fallback (Fig 5).

| item | status | why |
|---|---|---|
| competitor estimates: SafeBound, UCISketch (Fig 1), FactorJoin, BayesCard, DeepDB, the Postgres and DuckDB built-in estimators; NeuroCard and FLAT (shipped, not plotted) | shipped in `results/paper/` | third-party systems with their own setups; the learned models need multi-hour training (Table 2). They are the baselines, not the contribution. Origins: [`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md) |
| DBX estimates (Fig 1, Fig 2) | shipped | commercial database system under a commercial license, anonymized in the paper; cannot be redistributed or run by us for reviewers |
| competitor rows of Tables 1–2 | the paper's numbers (`results/paper/paper_numbers.json`) | measured by the respective systems |
| UCISketch's own code (Fig 1 UCISketch box, Fig 3, Table 1) | only its precomputed per-query and per-subquery estimates, in `output/uci_sketches_precomputed/` | third-party code under a non-commercial license. The CorrBound-s sketches use its `kwisehash` module, which `scripts/setup_sketches.sh` clones at setup (not vendored) |
| true cardinalities | shipped | computed by executing the queries; they are ground truth, not a result |
| CorrBound-d PostgreSQL times (Fig 5) and Q68 plans (Table 3) | not in `results/paper/`; produced by the optional PostgreSQL experiment | needs a PostgreSQL server with pg_hint_plan (on our host: PostgreSQL 18.3) |
| LpBound's Table 1 numbers (1.5 / 1.6 ms) | the values printed in the paper | our runner times LpBound's LPs as well (0.23 / 0.34 ms) |
| LpBound's Table 2 space for JOBlight and STATS (1.25 / 4.76 MB) | the paper's number (†) | the LpBound statistics tables are rebuilt and their build time is re-measured, but no script measures their size |
| results the paper mentions without a figure or table: STATS end-to-end speedups (Sec. 7.8), Fig 3 for JOBlight, Fig 4 for STATS | not plotted | not paper figures. Partly runnable: `run_sketches.py --prefiltered --benchmark joblight`; the STATS rank sweep CSVs are produced by `--R all`; the PostgreSQL script supports JOBlight only, so `reproduce.sh` does not compute the STATS subquery estimates (`accuracy_acyclic_tensor --benchmark stats --subqueries --R d --lpbound`, 11 min, by hand) |

---

## 8. Repository structure

```text
reproduce.sh                  master script (modes --figures-only | --quick | --core | --full | --setup-only)
Dockerfile, docker-compose.yml, docker/postgres/   experiment image; PostgreSQL 13 + pg_hint_plan image
requirements.txt, pyproject.toml, uv.lock          pinned Python dependencies (corrbound is installed editable)
scripts/
  setup_env.sh  setup_data.sh  build_duckdb.py  build_cpp.sh  setup_sketches.sh     environment, data, builds
  build_statistics.py  build_tensors.py                                              statistics, tensor pickles (Table 2)
  run_cyclic.py  run_sketches.py  run_estimation_paper.py  export_lps.py  run_lp_timing.py
  run_estimation_optimized.py  run_postgres_evaluation.py                            experiment drivers
  make_figures.py  make_tables.py  make_table_optimized.py  compare_with_paper.py  plot_style.py
  collect_paper_results.py                                    authors only: built results/paper from the authors' private working repositories
benchmarks/
  experiments/   accuracy_acyclic_tensor.py (CorrBound-d/-e, LpBound), accuracy_acyclic.py (CorrBound-s),
                 accuracy_cyclic.py (SM), estimation_time.py (= run_lp_timing), evaluation_time.py (PostgreSQL);
                 space_requirements.py, statistics_computation_time.py: legacy, not used by the workflow
  schemas/  workloads/{joblight,stats,subgraph_matching}/
src/corrbound/
  acyclic/ cyclic/ solver/ config/ duckdb_adapter/ tensor/ sketches/ uci_sketches/ join_corr/ utils/
  cpp_solver/corrbound_parallel/   C++ HiGHS LP timing runner (docs/LP_JSON_FORMAT.md)
  LpFlow/                          flow bound (Cython + HiGHS), LpBound on cyclic queries
  native/                          optimized C pipeline + ctypes wrapper + parity check (docs/OPTIMIZED_PIPELINE.md)
  preprocessing/                   legacy DegreeVectorBuilder, not used (see its README)
third_party/nlohmann/            vendored nlohmann/json 3.12.0 (MIT); HiGHS is cloned into third_party/HiGHS at build time
data/datasets/{stats,dblp,mcvs}/ CSVs (IMDB goes to data/datasets/imdb); data/sql_scripts/{duckdb,postgres}/
data/create_*_benchmark.sh, data/download_imdb_data.sh   legacy (use scripts/setup_data.sh)
results/paper/  results/reproduced/  results/authors_run_2026-09-24/  figures/  tables/  output/  logs/
docs/
THIRD_PARTY_NOTICES.md          licenses of the vendored/cloned third-party code, LpBound's copyright notice, dataset sources
.gitattributes                  LF line endings (shell scripts must not get CRLF on Windows checkouts)
```

### Documentation

| file | content |
|---|---|
| [`docs/REPRODUCIBILITY_NOTES.md`](docs/REPRODUCIBILITY_NOTES.md) | methodology and the per-item comparison with the paper for every figure and table |
| [`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md) | provenance of every file in `results/paper/` and which files each figure uses |
| [`docs/ESTIMATION_TIME.md`](docs/ESTIMATION_TIME.md) | Table 1: what the GIP and LP times measure, commands, results |
| [`docs/PRECOMPUTE.md`](docs/PRECOMPUTE.md) | Table 2: what the precompute time covers, implementation, results |
| [`docs/RUNTIME_ESTIMATES.md`](docs/RUNTIME_ESTIMATES.md) | per-step and per-mode durations of `reproduce.sh` |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker and Compose usage, volumes, disk/memory budget, static validation |
| [`docs/OPTIMIZED_PIPELINE.md`](docs/OPTIMIZED_PIPELINE.md) | the native C pipeline: design, blobs, parity, timing methodology |
| [`docs/LP_JSON_FORMAT.md`](docs/LP_JSON_FORMAT.md) | LP exchange format and CLI of the C++ HiGHS timing runner |
| [`docs/SKETCHES.md`](docs/SKETCHES.md) | CorrBound-s setup (torch, kwisehash), Fig 1/3 sketch runs, seed variance |
| [`docs/POSTGRES.md`](docs/POSTGRES.md) | PostgreSQL experiment (Fig 5, Table 3): setup, settings, results, differences from the paper |

---

## 9. License, citation, contact

**License.** MIT, see [`LICENSE`](LICENSE). CorrBound is built on the LpBound code base (MIT,
Copyright (c) 2025 Haozhe Zhang, Christoph Mayer, Mahmoud Abo Khamis, Dan Olteanu, Dan Suciu). The
native C pipeline (`src/corrbound/native/`) and the C++ LP runner were ported from the authors'
unpublished follow-up prototype (same authors, same license).

Third-party components ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):
- HiGHS: MIT; cloned (v1.7.2) and built by `scripts/build_cpp.sh`.
- nlohmann/json 3.12.0: MIT; vendored in `third_party/nlohmann/` (with its `LICENSE.MIT`); it contains
  code from Google Abseil (Apache-2.0) and Hedley (CC0), whose license texts are in
  `third_party/nlohmann/LICENSES/`.
- pg_hint_plan: BSD-3-Clause-style license (NTT); cloned (`REL13_1_3_11`) and built in the PostgreSQL
  Docker image.
- kwisehash: from UC Irvine's fast-multi-join-sketch, under a non-commercial "commercial reservation"
  license. It is **not vendored**: `scripts/setup_sketches.sh` clones it from GitHub at a pinned
  commit, and it is needed only for CorrBound-s. An image built with `WITH_SKETCHES=1` contains it, so
  do not redistribute such an image commercially.
- **Exception to the MIT license:** the classes `SignHash` and `BinHash` in
  `src/corrbound/sketches/hash_functions.py` (CorrBound-s) are adapted from fast-multi-join-sketch's
  `experiment.py` and are under its non-commercial license, shipped verbatim as
  `src/corrbound/sketches/LICENSE-fast-multi-join-sketch`; the file header names the origin and the
  changes.
- The UCISketch estimates in `output/uci_sketches_precomputed/` are outputs of that code.
- Datasets and workloads (STATS and STATS-CEB, JOB-light, DBLP and the SM queries; IMDB is downloaded,
  not shipped): sources, citations and terms in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
  They are not covered by the MIT license.

**Citation.** If you use this code, please cite the CorrBound paper and LpBound, which CorrBound
builds on:

```bibtex
@article{mayer2026corrbound,
  author    = {Christoph Mayer and Haozhe Zhang and Mahmoud Abo Khamis and Kyle Deeds and Dan Olteanu and Dan Suciu},
  title     = {CorrBound: Cardinality Estimation Accounting for Inter- and Intra-relation Correlations},
  journal   = {Proc. ACM Manag. Data},
  volume    = {4},
  number    = {1},
  articleno = {19},
  year      = {2026},
  month     = feb,
  doi       = {10.1145/3786633}
}

@article{zhang2025lpbound,
  author    = {Haozhe Zhang and Christoph Mayer and Mahmoud Abo Khamis and Dan Olteanu and Dan Suciu},
  title     = {LpBound: Pessimistic Cardinality Estimation Using $\ell_p$-Norms of Degree Sequences},
  journal   = {Proc. ACM Manag. Data},
  volume    = {3},
  articleno = {184},
  year      = {2025},
  doi       = {10.1145/3725321}
}
```

**Contact.** Christoph Mayer (<christoph.mayer2@uzh.ch>) and Haozhe Zhang (<haozhe.zhang@uzh.ch>),
University of Zurich. Please open an issue at <https://github.com/christophmayerm/CorrBound/issues> for
problems with the package.
