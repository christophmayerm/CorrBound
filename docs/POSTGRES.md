# PostgreSQL end-to-end evaluation (paper Fig. 5 and Table 3)

The paper (Sec. 7.8) injects the cardinality estimates of **all connected subqueries** of every
JOBlight query into PostgreSQL 13.14 with pg_hint_plan `Rows()` hints and measures the
end-to-end evaluation time:

* **Fig. 5**: evaluation time with CorrBound-d, LpBound and Postgres' own estimates relative to
  the time with true cardinalities (TrueCard), with parallelism on. The 70 queries are grouped by
  their TrueCard runtime (<=0.1 s, (0.1,1], (1,10], (10,100], >100 s; n = 15/15/35/4/1).
* **Table 3**: the plans (join order, join operators) and execution times for JOBlight-Q68 under
  the four estimators, with parallelism off and on.

This experiment needs a PostgreSQL server with pg_hint_plan and the IMDB database. It is
**optional**: none of the other figures and tables depend on it.

## What is shipped, what is recomputed

| item | where | note |
|---|---|---|
| subquery estimates (696 subqueries of the 70 queries) | `results/paper/accuracy_acyclic/joblight/subqueries/{truecardinality,lpbound,postgres,...}_joblight_subqueries.csv` | QueryID, SubqueryID, Tables (aliases), `<m>_Estimate` |
| evaluation times of the LpBound paper's PostgreSQL 13.14 run (TrueCard, LpBound, Postgres, ...) | `results/paper/evaluation_time/joblight/*_evaluation_time.csv` | QueryID, Runtime (s). The TrueCard buckets hold 15/15/35/4/1 queries, as in Fig. 5; the Q68 times (TrueCard 0.194 s, Postgres 4.268 s) are those of Table 3 (parallelism on). |
| CorrBound-d subquery estimates | not in `results/paper/` | produced by the accuracy run (or by this script, see below) |
| CorrBound-d evaluation times, Q68 plans | not in `results/paper/` | produced by this experiment |

**CorrBound-d and LpBound estimates.** The script injects the subquery estimates of the accuracy run,
`results/reproduced/accuracy_acyclic/joblight/subqueries/{corrbound_d_joblight_R250000,lpbound_joblight}_subqueries.csv`
(`reproduce.sh --core/--full` writes both in its `accuracy_subq_joblight` step). If the CorrBound-d file
is missing, the script computes the estimates of the 696 subqueries with the Python path:
sqlparse, DuckDB statistics, the CompressedTensor GIP and the Berge LP, with the R=250000 pickles; this
takes about 35 s, and the result is cached in
`results/reproduced/evaluation_time/joblight/subqueries/corrbound_d_joblight_R250000_subqueries.csv`.
If the LpBound file is missing, LpBound's estimates come from
`results/paper/accuracy_acyclic/joblight/subqueries/lpbound_joblight_subqueries.csv`. TrueCard always
comes from `results/paper/accuracy_acyclic/joblight/subqueries/`.

Requirements for computing the CorrBound-d subquery estimates: `data/duckdb/joblight_duckdb.db` with the CorrBound
statistics tables, plus the pickles `dict_vectors_k_way_join_joblight_250000.pkl` and
`dict_vectors_two_way_join_joblight.pkl`, read from `--tensor-dir`, else from `output/tensor_objs/`.
The core pipeline produces all of these.

## Running it

```bash
# connection (libpq variables; defaults: localhost / 5432 / imdb / OS user)
export PGHOST=localhost PGPORT=5433 PGUSER=postgres PGPASSWORD=corrbound PGDATABASE=imdblight

.venv/bin/python scripts/run_postgres_evaluation.py --quick          # 7 queries x 4 estimators x 1 run + Q68 plans: ~1-2 min
.venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3     # Fig 5 + Table 3: 70 q x 4 estimators x 3 runs, 1-3 h
```

Equivalent: `.venv/bin/python -m benchmarks.experiments.evaluation_time ...` (same options, see `--help`).
For every run, query and estimator, the script builds one `Rows(alias ... #N)` hint per subquery
(`#N` = rounded estimate, at least 1; Postgres = no hints). It then executes
`SELECT COUNT(*) FROM ...` with `statement_timeout` = `--timeout` (600 s) and records the client
wall-clock time (planning + execution), as the paper's code did. A timed-out query is recorded
with Runtime = timeout and Status = timeout.

* **Resumable**: every execution is appended to `*_runs.csv` immediately. A re-run skips
  (estimator, query, run) triples that are already recorded. If the settings differ from the
  recorded ones (estimate files and checksums, server version, parallelism, memory, JIT), the
  script refuses to continue; `--fresh` starts over.
* **Checks**: first, `EXPLAIN` (serial) verifies that the full-query `Rows()` hint is applied
  (top join's Plan Rows = hinted value). This passed for all 70 queries and all estimators.
* **Order**: for every run and query, the estimators run back to back. Their order rotates, so
  no estimator is always first; the first execution after a query switch is slower for
  millisecond queries. Before timing, every pending query runs once with TrueCard hints to warm
  the cache (`--no-warmup` skips this).
* **Cache reset**: the paper's code dropped the OS page cache and restarted PostgreSQL with sudo
  before each run. This is not done here. `--reset-cache-cmd 'docker restart corrbound-pg13 && sleep 20'`
  (or env `CORRBOUND_PG_RESET_CACHE_CMD`) runs a command of your choice before each run.
* **Table 3**: for every query in `--plan-queries` (default 68) and parallelism `off` and `on`,
  the script runs `EXPLAIN (ANALYZE, FORMAT JSON)` plus `--plan-runs` timed executions (default
  `--num-runs`). It extracts the join order and the bottom-up join operators (`NL`,
  `HASH(<build side>)`, `MERGE`). A `p` prefix marks a join that runs in parallel workers on a
  divided input: a hash join that probes a Parallel Seq Scan, or a Parallel Hash Join.

Session settings, replicating the paper's server where a session can:
`work_mem = 2GB`, `effective_cache_size = 32GB`, `max_parallel_workers = 6`,
`max_parallel_workers_per_gather = 2` (PG13 default = "parallelism on"; 0 for "off"),
`jit = off` (`--jit on|server` to change), `enable_memoize = off` (PostgreSQL 13 has no Memoize;
`--memoize` keeps it). `shared_buffers = 4GB` and `max_worker_processes = 8` need a restart and
are set in `docker/postgres/postgresql.paper.conf`. `--analyze` re-runs ANALYZE on the six
JOBlight tables. The paper's code ran ANALYZE before each estimator; the Docker init runs
`VACUUM ANALYZE` once.

### Outputs (`results/reproduced/evaluation_time/joblight/`)

| file | content |
|---|---|
| `{truecardinality,corrbound_d,lpbound,postgres}_evaluation_time.csv` | QueryID, Runtime (mean over runs, s): input of Fig. 5 |
| `*_evaluation_time_runs.csv` | QueryID, Run, Runtime, Status, Load1 (1-min load average), Timestamp |
| `evaluation_run_info.json` | server settings and versions, estimate files and checksums, `uptime` samples, hint check, Fig. 5 bucket medians (this run vs. the shipped files) |
| `q68_plans.json`, `q68_plans.md` | Table 3: per estimator and parallelism: join order, operators, mean/median/min time of the timed runs, EXPLAIN ANALYZE times, per-join estimated vs. actual rows, the hints, the full plan JSON, and the paper's row |
| `subqueries/corrbound_d_joblight_R250000_subqueries.csv` | the recomputed CorrBound-d subquery estimates |
| `*_parallel_off*` | the same, for `--parallel off` |

## Option A: Docker (PostgreSQL 13 + pg_hint_plan, as in the paper)

`docker/postgres/Dockerfile` starts from `postgres:13-bookworm` (PostgreSQL 13.23, Debian 12).
It builds pg_hint_plan from https://github.com/ossc-db/pg_hint_plan.git, tag `REL13_1_3_11` (= the head of the
`PG13` branch; build argument `PG_HINT_PLAN_REF`), with
PGXS, and appends `postgresql.paper.conf` to the configuration: pg_hint_plan in
`session_preload_libraries`, `shared_buffers = 4GB`, `work_mem = 2GB`,
`effective_cache_size = 32GB`, `max_worker_processes = 8`, `max_parallel_workers = 6`. On first
start, the init script `initdb/10-corrbound-imdb.sh` runs
`data/sql_scripts/postgres/imdb/load_imdb.sh`. That script creates the `imdb` database from the
CSVs mounted at `/data/imdb` (`schema.sql`, `imdb_create.sql`, `fkindexes.sql`, `VACUUM ANALYZE`)
and then, as in the paper, the reduced copy `imdblight` (`CreateJOBLightDB.sql`).

```bash
# from the repository root; data/datasets/imdb holds the 21 IMDB CSVs (scripts/setup_data.sh)
docker build -t corrbound-pg13 docker/postgres                 # ~3-5 min
#   exact paper minor version: --build-arg PG_IMAGE=postgres:13.14-bookworm
#   other pg_hint_plan tag or branch (default REL13_1_3_11): --build-arg PG_HINT_PLAN_REF=PG13
docker run -d --name corrbound-pg13 --shm-size=8g -p 127.0.0.1:5433:5432 \
  -e POSTGRES_PASSWORD=corrbound \
  -v "$(readlink -f data/datasets/imdb)":/data/imdb:ro \
  -v "$PWD/data/sql_scripts/postgres":/opt/corrbound/sql:ro \
  -v corrbound-pg13-data:/var/lib/postgresql/data \
  corrbound-pg13
docker logs -f corrbound-pg13        # IMDB load ~10-20 min; wait for "CorrBound: IMDB loaded"
                                     # and "database system is ready to accept connections"

export PGHOST=localhost PGPORT=5433 PGUSER=postgres PGPASSWORD=corrbound PGDATABASE=imdblight
.venv/bin/python scripts/run_postgres_evaluation.py --quick
.venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3
```

Notes:
* The mounted files must be readable by the container's `postgres` user (uid 999). This holds for
  a fresh clone and download with umask 022. With umask 077 (as on the development machine), run
  `chmod -R a+rX data/sql_scripts/postgres "$(readlink -f data/datasets/imdb)"` first. The
  scripts stop with a clear message otherwise.
* `--shm-size=8g`: parallel hash joins allocate dynamic shared memory in `/dev/shm`. Docker's
  64 MB default makes them fail with "could not resize shared memory segment".
* Resources: about 20 GB in the data volume (`imdb` and `imdblight`, with indexes). At least
  16 GB RAM is recommended (4 GB shared buffers, 2 GB `work_mem` per hash/sort node).
  `CORRBOUND_CREATE_IMDBLIGHT=0` skips `imdblight`; then use `PGDATABASE=imdb`.
* The client can also run in another container. Put it on the same Docker network and set
  `PGHOST=corrbound-pg13 PGPORT=5432`.
* `apt.postgresql.org` still ships PostgreSQL 13 (end of life since Nov 2025). If
  `postgresql-server-dev-13` at the image's version is missing there, the Dockerfile falls back to
  `apt-archive.postgresql.org` (`<codename>-pgdg-archive`), which also has 13.14.
* The image was validated statically (it was not built on the development machine, which has no
  access to the Docker daemon). Checked: `postgres:13-bookworm` and `postgres:13.14-bookworm` exist on Docker Hub. The official
  PG13 bookworm Dockerfile sets `PG_MAJOR=13` and `PG_VERSION=13.23-1.pgdg12+1`, keeps the pgdg
  apt source, and uses `/usr/share/postgresql/postgresql.conf.sample` as the initdb sample.
  `postgresql-server-dev-13 13.23-1.pgdg12+1` is in `bookworm-pgdg`; 13.14-1.pgdg120+1/+2 are in
  `bookworm-pgdg-archive`. Its dependencies `clang-19` and `llvm-19-dev` are in Debian bookworm.
  `pg_config` and PGXS (`/usr/lib/postgresql/13/bin/pg_config`, `lib/pgxs/`) are in
  `postgresql-client-13`. The branch `PG13` exists (pg_hint_plan 1.3.11), and its Makefile takes
  `PG_CONFIG` from the command line. `load_imdb.sh` and `CreateJOBLightDB.sql` were tested
  against PostgreSQL 18 on a 2000-row sample of every CSV.

## Option B: an existing PostgreSQL server (bare metal)

Any PostgreSQL >= 13 with pg_hint_plan works. The script runs `LOAD 'pg_hint_plan'`; non-superusers
need pg_hint_plan in `session_preload_libraries` or `shared_preload_libraries`. Load IMDB with

```bash
PGHOST=... PGPORT=... PGUSER=... CREATE_IMDBLIGHT=1 bash data/sql_scripts/postgres/imdb/load_imdb.sh data/datasets/imdb
```

(`imdb_create.sql` now contains the placeholder `@IMDB_DIR@`, which `load_imdb.sh` substitutes;
psql does not expand variables inside `\copy`.) Then run the script as above with the PG*
variables set.

## Results on the development machine (PostgreSQL 18.3, not 13.14)

Setup: a local PostgreSQL 18.3 build with pg_hint_plan 1.8.0 in `session_preload_libraries`
and `shared_buffers = 4GB` (server) plus the session settings above. JIT is not compiled in
(`pg_jit_available() = false`), so `--jit` has no effect there. The database is `imdb` (all JOB
tables and the `fkindexes.sql` indexes), not `imdblight`, and it was last analyzed in July 2026.
The host is a shared 2x Xeon Silver 4214 (48 threads). During the snapshot's run its 1-minute load
average was 11-15 at the run boundaries and 11-30 per execution (`Load1` in `*_runs.csv`), so
absolute times are noisy.

**The snapshot's run** (2026-09-24 05:39-07:24) injected what `--full` injects: the CorrBound-d and
LpBound subquery estimates of the accuracy run (they agree with the snapshot's
`accuracy_acyclic/joblight/subqueries/` files on all 696 subqueries to within 0.5%, max |log2
difference| 0.0072). Its files are in `results/authors_run_2026-09-24/evaluation_time/joblight/`
(per-query means `*_evaluation_time.csv`, every execution in `*_runs.csv`, `evaluation_run_info.json`,
`q68_plans.json` / `.md`), and `figures/authors_run_2026-09-24/fig5_*` and
`tables/authors_run_2026-09-24/table3_*` are drawn from them.

Commands and measured wall-clock times (2026-09-23/24; server `PGHOST=<socket dir> PGPORT=5435 PGDATABASE=imdb`):

| command | time |
|---|---|
| `scripts/run_postgres_evaluation.py --num-runs 3 --fresh` (Fig 5 + Table 3, 70 q x 4 estimators x 3 runs) | 1 h 45 min: warm-up 7 min, runs 33/30/34 min, Q68 plans 1 min |
| `... --quick` (7 queries, 1 run, Q68 plans, recomputing the CorrBound-d subquery estimates into an empty `--results-dir`) | 57 s, of which 23 s for the 696 CorrBound-d subquery estimates |
| `... --what summary` (no database) | 0.5 s |
| `scripts/make_figures.py --source reproduced --figures 5` / `scripts/make_tables.py --source reproduced` | 2 s / 0.6 s |

All 840 timed executions of the snapshot's run finished with status `ok` (no timeouts).

### Fig. 5 (`figures/fig5_postgres_evaluation.pdf`)

Median of Runtime(estimator) / Runtime(TrueCard) per TrueCard bucket. Printed by `--what summary`
(`--results-dir results/authors_run_2026-09-24` for the snapshot; no database needed); the figure
shows the full boxplots.

| estimator | <=0.1 s | (0.1,1] s | (1,10] s | (10,100] s | >100 s |
|---|---|---|---|---|---|
| **this run, buckets from this run's TrueCard (n = 13/18/33/5/1)** | | | | | |
| CorrBound-d | 0.96 | 1.00 | 1.00 | 0.98 | 0.98 |
| LpBound | 1.00 | 1.00 | 1.00 | 0.97 | 0.96 |
| Postgres | 1.03 | 1.01 | 1.01 | 1.04 | 1.40 |
| **this run, buckets from the shipped TrueCard times (n = 15/15/35/4/1, as in the paper)** | | | | | |
| CorrBound-d | 0.97 | 1.00 | 1.00 | 0.97 | 0.98 |
| LpBound | 1.01 | 1.00 | 1.00 | 0.96 | 0.96 |
| Postgres | 1.03 | 1.03 | 1.00 | 1.04 | 1.40 |
| **shipped files (PostgreSQL 13.14; TrueCard, LpBound, Postgres)** | | | | | |
| LpBound | 1.08 | 0.99 | 1.00 | 0.97 | 0.99 |
| Postgres | 0.96 | 1.02 | 1.02 | 1.01 | 1.33 |

Largest ratios in this run: CorrBound-d 2.76x (<=0.1 s) and 1.45x ((0.1,1] s), LpBound 8.01x and 3.25x,
Postgres 21.0x and 22.7x. Sum of the per-query means over the 70 queries: TrueCard 459.9 s,
CorrBound-d 449.8 s, LpBound 447.0 s, Postgres 579.5 s. Per query, this run's TrueCard times are
1.07x the shipped ones (median; IQR 0.98-1.14).

The median run-to-run coefficient of variation of the TrueCard times is 6.6 % (90th percentile 27 %)
on this shared host, so single queries are noisy. The bucket medians are the robust part. They reproduce the paper's picture: all three estimators are
close to TrueCard in most buckets, and Postgres' own estimates are the slowest for the >100 s query
(1.40x vs. 1.33x in the shipped files).

### Table 3 (`tables/table3_q68_plans.tex`, `evaluation_time/joblight/q68_plans.md`)

Time = mean of 3 executions of `SELECT COUNT(*)` (client wall clock). Paper values are in parentheses.

| estimator | paral. | join order (paper) | join operators (paper) | time s (paper) |
|---|---|---|---|---|
| TrueCard | off | mk,t,ci,mi,mc (same) | NL, NL, NL, NL (same) | 0.309 (0.186) |
| CorrBound-d | off | mk,t,ci,mi,mc (same) | NL, NL, NL, HASH(mk,t,ci,mi) (same) | 0.601 (0.409) |
| LpBound | off | **mk,t,mi,ci,mc** (mk,t,ci,mi,mc) | NL, NL, NL, HASH(mc) (same) | 1.150 (0.759) |
| Postgres | off | mk,mc,t,mi,ci (same) | NL, NL, NL, NL (same) | 6.690 (4.291) |
| TrueCard | on | mk,t,ci,mi,mc (same) | NL, NL, NL, NL (same) | 0.297 (0.194) |
| CorrBound-d | on | mk,t,ci,mi,mc (same) | NL, NL, NL, pHASH(mk,t,ci,mi) (same) | 0.297 (0.459) |
| LpBound | on | **t,mk,mi,ci,mc** (mk,t,ci,mi,mc) | **pMERGE, pNL, pNL**, pHASH(mc) (NL, NL, NL, pHASH(mc)) | 0.717 (0.675) |
| Postgres | on | mk,mc,t,mi,ci (same) | NL, NL, NL, NL (same) | 4.868 (4.268) |

Six of the eight plans are identical to the paper's, including both CorrBound-d plans (injected
`MK ⋈ T` estimate 339, true 199). LpBound builds its last hash join on `mc` as in the paper, but
PostgreSQL 18 joins `mi` before `ci` and, with parallelism on, parallelizes the lower joins. The
ranking TrueCard < CorrBound-d < LpBound < Postgres, the paper's point, holds with parallelism off;
with parallelism on, CorrBound-d equals TrueCard (0.297 s each) and stays ahead of LpBound and
Postgres. A `--quick` run gave the same eight plans.

### Differences from the paper's setup (PostgreSQL 18.3 vs. 13.14)

* Server: PostgreSQL 18.3 with pg_hint_plan 1.8.0, not 13.14 with pg_hint_plan PG13 (1.3.x). The
  planners differ, for example in cost constants and parallel plan choices. Memoize (PG14+) was disabled to match PG13. JIT is not compiled in (the paper's PG13 default is `jit = on`).
* Database: the full `imdb` database, analyzed in July 2026, not `imdblight` with the paper's
  ANALYZE. Postgres' own estimates therefore come from different statistics. Its Q68 plan is still the paper's.
* Hardware and noise: a shared 48-thread Xeon host (load 11-30 during the snapshot's run).
  There was no OS cache drop or server restart between runs (the paper's code did both). Per query, the median absolute times are
  1.07x (TrueCard), 1.03x (LpBound) and 1.06x (Postgres) the shipped PostgreSQL 13.14 times.
* The Docker image (`docker/postgres`, PostgreSQL 13 + pg_hint_plan PG13) is the reference setup.
  It was validated statically (see `docs/DOCKER.md`); it was not built on the development machine.
