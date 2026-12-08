# CorrBound: Cardinality Estimation Accounting for Inter- and Intra-relation Correlations

This repository is the SIGMOD 2026 Availability & Reproducibility (ARI) package of the paper

> Christoph Mayer, Haozhe Zhang, Mahmoud Abo Khamis, Kyle Deeds, Dan Olteanu, and Dan Suciu.
> **CorrBound: Cardinality Estimation Accounting for Inter- and Intra-relation Correlations.**
> Proc. ACM Manag. Data (PACMMOD) 4, 1 (SIGMOD 2026), Article 19, February 2026.
> <https://doi.org/10.1145/3786633>

CorrBound is a pessimistic cardinality estimator for multi-join queries (acyclic or cyclic) with
equality and range predicates. Its estimate is the optimal value of a linear program (LP) whose
constraints are Shannon inequalities and three kinds of data statistics: the ℓp-norms of degree
sequences that LpBound uses, statistics on the correlation between the join columns of one relation,
and generalized inner products (GIP) of the degree vectors of join columns in different relations.
The paper evaluates three variants: **CorrBound-e** keeps the degree vectors exact, **CorrBound-d**
compresses them with a low-rank tensor decomposition, and **CorrBound-s** with sketches. CorrBound
extends [LpBound](https://github.com/fdbresearch/LpBound) (SIGMOD 2025) and is built on its code base.

**Artifact.** Source: <https://github.com/christophmayerm/CorrBound>.

One script, [`reproduce.sh`](reproduce.sh), builds everything, runs all experiments of Sec. 7 of the
paper and regenerates every figure and table. It runs in Docker or on bare metal.

Changes to the package are listed in [`CHANGELOG.md`](CHANGELOG.md).

## Contents

1. [Requirements](#1-requirements)
2. [Setup and run](#2-setup-and-run)
3. [Experiments](#3-experiments)
4. [Repository structure](#4-repository-structure)
5. [License, citation, contact](#5-license-citation-contact)

---

## 1. Requirements

**Hardware.** The paper's experiments ran on an Intel Xeon Silver 4214 (48 hardware threads) with
193 GB of memory under Debian Linux. The package needs an x86-64 CPU with AVX2, at least 32 GB of
memory (the PostgreSQL experiment uses 4 GB of shared buffers and up to about 9 GB of shared memory for
parallel hash joins; the other experiments use about 10 GB) and about 30 GB of
free disk space (about 45 GB with Docker). Timings depend on the machine; a machine like the paper's gives comparable times.

**Software.** The package uses the versions of the paper:

| component | version |
|---|---|
| DuckDB (statistics) | 0.10.1 |
| HiGHS (LP solver) | 1.7.2 |
| PostgreSQL (Fig 5, Table 3) | 13.14 with pg_hint_plan |
| Python | 3.11; packages pinned in [`requirements.txt`](requirements.txt) |

With Docker, only Docker with Compose is needed. On bare metal: Python 3.11 (with `venv` and
headers), `gcc`/`g++`, `make`, `cmake`, `git`, `curl`, `tar`, bash ≥ 4 with GNU coreutils, and a
PostgreSQL 13.14 server with pg_hint_plan (see [`docs/POSTGRES.md`](docs/POSTGRES.md)).

**Network.** PyPI, GitHub (HiGHS, pg_hint_plan and kwisehash are cloned at build time),
download.pytorch.org (CPU torch for CorrBound-s), Docker Hub for the base images, and the IMDB
download (`imdb.tgz`, 1.2 GB) unless `CORRBOUND_IMDB_DIR` points to an existing copy of the CSVs.

**IMDB dataset.** `scripts/setup_data.sh` (called by `reproduce.sh`) downloads `imdb.tgz` of the Join
Order Benchmark, verifies its SHA-256 and extracts it. It tries these sources in order and moves on
to the next one if a download fails or the checksum does not match:

1. <https://event.cwi.nl/da/job/imdb.tgz> (the original at CWI)
2. <https://seafile.ifi.uzh.ch/f/adf40e809b1d413b88d8/?dl=1> (an identical copy at the University of Zurich)

```text
SHA-256 (imdb.tgz, 1,263,193,115 bytes) = 25f9d893c54f903366e0c263f88db0d429dbc2b159d4987ebc1e203242a7e988
```

The checksums of the extracted CSVs are in [`data/datasets/imdb_csv.sha256`](data/datasets/imdb_csv.sha256).
To verify a copy of the CSVs (e.g. the one given with `CORRBOUND_IMDB_DIR`):

```bash
(cd /path/to/imdb_csv && sha256sum -c /path/to/CorrBound/data/datasets/imdb_csv.sha256)
```

`IMDB_URLS` (space-separated) replaces the list of sources.

---

## 2. Setup and run

### Docker (recommended)

Build the images on the machine that runs them (the native code is compiled with `-march=native`).
From the repository root:

```bash
export CORRBOUND_IMDB_DIR=/abs/path/to/imdb_csv                # optional: an existing IMDB copy
docker compose --profile postgres build                         # experiment image + PostgreSQL 13.14 image
docker compose run --rm corrbound ./reproduce.sh --setup-only  # IMDB (download), DuckDB databases, builds
docker compose up -d postgres                                   # PostgreSQL 13.14 + pg_hint_plan; loads IMDB
docker compose logs -f postgres                                 # wait for "CorrBound: IMDB loaded"
docker compose run --rm corrbound ./reproduce.sh --quick        # optional smoke test, ~10 min
docker compose run --rm corrbound ./reproduce.sh                # all experiments, about 3-4 h
docker compose stop postgres
```

If `CORRBOUND_IMDB_DIR` is used, it must be set for every `docker compose` command. Results,
figures and tables are written into the checkout (`results/`, `figures/`, `tables/`, `logs/`). Details:
[`docs/DOCKER.md`](docs/DOCKER.md).

### Bare metal

```bash
./reproduce.sh --setup-only   # Python environment, IMDB download, DuckDB databases, builds
# PostgreSQL 13.14 + pg_hint_plan with the paper's configuration, IMDB loaded:
#   docs/POSTGRES.md, Option B (build recipe and load_imdb.sh, about 10 min)
export PGHOST=localhost PGPORT=5433 PGUSER=$USER PGDATABASE=imdblight
./reproduce.sh --quick        # optional smoke test, ~10 min
./reproduce.sh                # all experiments, about 3-4 h
```

Without the PostgreSQL server, `reproduce.sh` runs everything except Fig 5 and Table 3 and reports
the PostgreSQL steps as failed or skipped.

### `reproduce.sh`

| command | what it does | output |
|---|---|---|
| `./reproduce.sh` | all experiments of Sec. 7 and all figures and tables | `results/reproduced/`, `figures/`, `tables/` |
| `./reproduce.sh --quick` | smoke test of the whole pipeline on STATS with a few queries; it checks the setup, not the paper's numbers | `results/quick/`, `figures/quick/`, `tables/quick/` |

Useful options: `--dry-run` (prints every step with its command and estimated duration), `--resume`
(continues an interrupted run), `--skip-setup`, `--results-dir DIR`, `--threads N`, `--jobs N`;
`./reproduce.sh --help` lists all. Every run writes a log and a per-step summary to `logs/`.

### Long and unattended runs

The full run takes about 3-4 h, the PostgreSQL step (Fig 5, Table 3) about 2 h of it. To keep it
running when the terminal or SSH session is closed, start it in `tmux` (detach with Ctrl-b d, reattach
with `tmux attach -t corrbound`) or with `nohup`:

```bash
tmux new -s corrbound                          # inside tmux (export CORRBOUND_IMDB_DIR here if used):
docker compose run --rm corrbound ./reproduce.sh
# or, without tmux (-T: no terminal, so no pseudo-TTY):
mkdir -p logs && nohup docker compose run --rm -T corrbound ./reproduce.sh < /dev/null > logs/nohup_full.out 2>&1 &
# bare metal: ./reproduce.sh in tmux, or
mkdir -p logs && nohup ./reproduce.sh < /dev/null > logs/nohup_full.out 2>&1 &
tail -f "$(ls -t logs/reproduce_full_*.log | head -1)"    # progress
```

The per-step summary is printed at the end of the log and written next to it (`.summary.tsv`).

After an interruption or a reboot, start PostgreSQL again and continue with `--resume` (same mode and
options as before):

```bash
docker compose up -d postgres                     # database kept in the pgdata volume, nothing is reloaded
docker compose exec postgres pg_isready -U postgres         # wait for "accepting connections"
docker compose run --rm corrbound ./reproduce.sh --resume   # or in tmux / with nohup as above
```

Bare metal: start the server with `pg_ctl ... start` ([`docs/POSTGRES.md`](docs/POSTGRES.md), Option B),
set the `PG*` variables again and run `./reproduce.sh --resume`. `--resume` skips the steps that
finished in an earlier run (markers in `logs/reproduce_state/`); the setup, build and figure/table steps
run again (quick when done), and an interrupted step starts over, except the PostgreSQL step, which
continues with the executions not yet recorded. A failed PostgreSQL query execution is recorded in
`results/reproduced/evaluation_time/joblight/evaluation_failures.csv`, the step continues and is
reported as failed, and `--resume` retries only the failed executions. Docker details:
[`docs/DOCKER.md`](docs/DOCKER.md#long-and-unattended-runs).

---

## 3. Experiments

| paper item | Sec. | experiment | output | runtime |
|---|---|---|---|---|
| Fig 1: errors on acyclic queries | 7.2 | `accuracy_acyclic_tensor`, `run_sketches.py` | `figures/fig1_accuracy_acyclic.pdf` | ~35 min |
| Fig 2: errors on cyclic queries | 7.3 | `run_cyclic.py` | `figures/fig2_accuracy_cyclic.pdf` | ~12 min |
| Table 1: estimation time | 7.4 | `run_estimation_paper.py` | `tables/table1_estimation_time.tex` | ~50 min |
| Table 2: precompute time and space | 7.5 | `build_statistics.py`, `build_tensors.py`, `run_sketches.py`, `run_cyclic.py` | `tables/table2_precompute_space.tex` | (with Fig 1, 2) |
| Fig 3: CorrBound-s vs. UCISketch, pre-filtered | 7.6 | `run_sketches.py --prefiltered` | `figures/fig3_sketch_prefiltered.pdf` | ~2 min |
| Fig 4: CorrBound-d per tensor rank | 7.7 | `build_tensors.py`, `accuracy_acyclic_tensor --R all` | `figures/fig4_rank_sweep.pdf` | (with Fig 1) |
| Fig 5, Table 3: PostgreSQL end-to-end | 7.8 | `run_postgres_evaluation.py` | `figures/fig5_postgres_evaluation.pdf`, `tables/table3_q68_plans.tex` | ~2 h |

`reproduce.sh` runs all of them; `./reproduce.sh --dry-run` prints the exact commands. The commands
below run single experiments by hand (from the repository root, after `./reproduce.sh --quick` or
the setup steps have created `.venv` and the data). They write to `results/reproduced/`; the figures and
tables are made with

```bash
.venv/bin/python scripts/make_figures.py --source reproduced     # figures/
.venv/bin/python scripts/make_tables.py --source reproduced      # tables/
```

The figures are written as PDF and PNG. The tables are LaTeX files (booktabs), plus `tables/preview.pdf`
with all tables if `pdflatex` is installed; it is optional. If a result file of LpBound or a CorrBound
variant is missing from `results/reproduced/` (an experiment not run), its input is taken from
`results/paper/` and marked: grey hatched boxes in the figures, `*` in the tables, and a note under the
figure. `figures/provenance_reproduced.json` lists the source file of every series.

**Competitors.** The estimates of SafeBound, UCISketch, FactorJoin, BayesCard, DeepDB, DBX, DuckDB and
Postgres, and the true cardinalities, are the paper's result files in [`results/paper/`](results/paper)
(listed in [`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md)); the figures read them
from there. These are third-party systems with their own environments (the learned estimators need
hours of training; DBX is a commercial system that cannot be redistributed), so they are not re-run.
`make_figures.py --source paper` and `make_tables.py --source paper` draw Figs 1–3 and Tables 1–3 from the
paper's result files (`figures/paper/`, `tables/paper/`); Figs 4 and 5 are drawn from a run of the
experiments.

### Fig 1: estimation errors for acyclic queries

The 70 JOBlight and 146 STATS queries, with CorrBound-d (tensor rank R = 250,000 for JOBlight and
15,000 for STATS), CorrBound-e (exact degree vectors, R = 9,000,000), CorrBound-s (5 × 4096 and 5 × 512
sketches) and LpBound. Estimation error = max(1, estimate) / max(1, true cardinality).

```bash
.venv/bin/python scripts/build_statistics.py --benchmark stats joblight                     # statistics (precompute time)
.venv/bin/python scripts/build_tensors.py --benchmark stats joblight                        # tensor decompositions of all ranks
.venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark stats joblight --R all --lpbound
scripts/setup_sketches.sh && .venv/bin/python scripts/run_sketches.py                       # CorrBound-s (torch, kwisehash)
```

CorrBound-s draws random hash functions; `run_sketches.py` uses `--seed 0`.

### Fig 2: estimation errors for cyclic queries

The 400 subgraph-matching queries on DBLP, with CorrBound-e and LpBound (flow bound).

```bash
.venv/bin/python scripts/run_cyclic.py --mode corrbound_e --recompute-stats
.venv/bin/python scripts/run_cyclic.py --mode lpbound
```

### Table 1: estimation time

Mean time per query to estimate the query and all its connected subqueries. For the CorrBound
variants the time is split into the generalized inner products (GIP) and the LPs:
- **GIP**: per query, the time of all its generalized inner products in the Python implementation,
  one call per query (measured by the accuracy experiment of Fig 1; CorrBound-s by `run_sketches.py`).
- **LP**: building and solving the LPs of all subqueries of a query in parallel with HiGHS 1.7.2
  (C++ runner, one HiGHS instance per thread); 10 runs per query, the first dropped.

```bash
.venv/bin/python scripts/run_estimation_paper.py     # exports the LPs (export_lps.py) and times them (run_lp_timing.py)
```

### Table 2: precompute time and space

The time to compute the statistics and the space to store them, for JOBlight, STATS and SM. The
CorrBound numbers come on top of LpBound's.

```bash
.venv/bin/python scripts/build_statistics.py --benchmark stats joblight      # LpBound
.venv/bin/python scripts/build_tensors.py --benchmark stats joblight         # CorrBound-d/-e
.venv/bin/python scripts/run_sketches.py                                     # CorrBound-s
.venv/bin/python scripts/run_cyclic.py --mode corrbound_e --recompute-stats  # SM
```

### Fig 3: CorrBound-s vs. UCISketch on pre-filtered inputs

STATS with the input relations filtered by the query predicates. CorrBound-s takes the 2- and 3-way
join-size estimates of 5 × 10k count sketches built on the filtered relations (shipped in
`output/uci_sketches_precomputed/`, computed with the UCISketch code) and solves its LP.

```bash
.venv/bin/python scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000
```

### Fig 4: CorrBound-d for different compression levels

JOBlight with tensor ranks R = 50k, 100k, 250k, 500k, 750k, 1M and 9M: estimation error, space and
GIP time per rank. The inputs come from the Fig 1 commands (`--R all`).

### Fig 5 and Table 3: PostgreSQL end-to-end runtime

The estimates of all connected subqueries of the 70 JOBlight queries (CorrBound-d, LpBound,
PostgreSQL's own, true cardinalities) are injected into PostgreSQL 13.14 with pg_hint_plan; Fig 5
shows the evaluation times relative to the true cardinalities, Table 3 the plans of JOBlight-Q68.
Setup of the server: [`docs/POSTGRES.md`](docs/POSTGRES.md).

```bash
.venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark joblight --subqueries --R d --lpbound   # subquery estimates
.venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3
```

### Optimized native implementation (for benchmarking)

Besides the Python implementation used by `reproduce.sh`, the package contains a native C
implementation of the steps before the LP (SQL parsing, statistics lookup and the generalized inner
products, AVX2 + OpenMP) for STATS and JOBlight, in `src/corrbound/native/`. It is not part of the
experiments above. Build, parity check against the Python implementation, and per-query timing:

```bash
bash src/corrbound/native/build.sh                                            # libcorrnative.so (x86-64 with AVX2)
.venv/bin/python -m corrbound.native.parity_check --benchmark stats --threads 8
.venv/bin/python scripts/export_lps.py --benchmark stats --variant corrbound_d   # LPs for the timing's LP part
.venv/bin/python scripts/run_estimation_optimized.py --benchmark stats --threads 8
```

Details (Python API, inputs, outputs, limitations): [`docs/OPTIMIZED_PIPELINE.md`](docs/OPTIMIZED_PIPELINE.md).

---

## 4. Repository structure

```text
reproduce.sh                  master script
Dockerfile, docker-compose.yml, docker/postgres/   experiment image; PostgreSQL 13.14 + pg_hint_plan image
requirements.txt, pyproject.toml, uv.lock          pinned Python dependencies
scripts/                      setup, build, experiment drivers, make_figures.py, make_tables.py
benchmarks/                   workloads (JOBlight, STATS, SM and their subqueries), schemas, experiment code
src/corrbound/                the estimator (Python), C++ LP runner (cpp_solver/), flow bound (LpFlow/), C kernels (native/)
data/                         STATS, DBLP and MCV CSVs, SQL scripts (IMDB is downloaded)
results/paper/                the paper's result files, including the competitors and the true cardinalities
results/reproduced/           written by the experiments (not in git)
figures/, tables/             written by make_figures.py / make_tables.py
output/                       intermediate files (statistics SQL, tensor pickles, sketches, LP exports)
CHANGELOG.md                  changes to the package, by date
docs/                         DOCKER.md, POSTGRES.md, OPTIMIZED_PIPELINE.md, LP_JSON_FORMAT.md, PAPER_RESULTS_MANIFEST.md
THIRD_PARTY_NOTICES.md        licenses of third-party code and dataset sources
```

---

## 5. License, citation, contact

**License.** MIT, see [`LICENSE`](LICENSE). CorrBound is built on the LpBound code base (MIT,
Copyright (c) 2025 Haozhe Zhang, Christoph Mayer, Mahmoud Abo Khamis, Dan Olteanu, Dan Suciu).

Third-party components ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):
- HiGHS: MIT; cloned (v1.7.2) and built by `scripts/build_cpp.sh`.
- nlohmann/json 3.12.0: MIT; vendored in `third_party/nlohmann/` (with its `LICENSE.MIT`); it contains
  code from Google Abseil (Apache-2.0) and Hedley (CC0), whose license texts are in
  `third_party/nlohmann/LICENSES/`.
- pg_hint_plan: BSD-3-Clause-style license (NTT); cloned (`REL13_1_3_11`) and built in the PostgreSQL
  Docker image.
- kwisehash: from UC Irvine's fast-multi-join-sketch, under a non-commercial "commercial reservation"
  license. It is **not vendored**: `scripts/setup_sketches.sh` clones it from GitHub at a pinned
  commit, and it is needed only for CorrBound-s. The Docker image contains it (`WITH_SKETCHES=1`, the
  default), so do not redistribute the image commercially.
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

**Contact.** Christoph Mayer (<christoph.mayer2@uzh.ch>),
University of Zurich. Please reach out by email or open an issue at <https://github.com/christophmayerm/CorrBound/issues> for
problems with the package.
