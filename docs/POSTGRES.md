# PostgreSQL end-to-end evaluation (paper Fig. 5 and Table 3)

The paper (Sec. 7.8) injects the cardinality estimates of **all connected subqueries** of every
JOBlight query into PostgreSQL 13.14 with pg_hint_plan `Rows()` hints and measures the
end-to-end evaluation time:

* **Fig. 5**: evaluation time with CorrBound-d, LpBound and Postgres' own estimates relative to
  the time with true cardinalities (TrueCard), with parallelism on. The 70 queries are grouped by
  their TrueCard runtime (<=0.1 s, (0.1,1], (1,10], (10,100], >100 s); the number of queries per
  group depends on the machine's TrueCard runtimes.
* **Table 3**: the plans (join order, join operators) and execution times for JOBlight-Q68 under
  the four estimators, with parallelism off and on.

This experiment needs a PostgreSQL 13.14 server with pg_hint_plan and the IMDB database. It is
part of the default `reproduce.sh` run; none of the other figures and tables depend on it.

## What is shipped, what is recomputed

| item | where | note |
|---|---|---|
| subquery estimates (696 subqueries of the 70 queries) | `results/paper/accuracy_acyclic/joblight/subqueries/{truecardinality,lpbound,postgres,...}_joblight_subqueries.csv` | QueryID, SubqueryID, Tables (aliases), `<m>_Estimate` |
| evaluation times (TrueCard, LpBound, Postgres, ...) | `results/paper/evaluation_time/joblight/*_evaluation_time.csv` | QueryID, Runtime (s) |
| CorrBound-d subquery estimates | not in `results/paper/` | produced by the accuracy run (or by this script, see below) |
| CorrBound-d evaluation times, Q68 plans | not in `results/paper/` | produced by this experiment |

**CorrBound-d and LpBound estimates.** The script injects the subquery estimates of the accuracy run,
`results/reproduced/accuracy_acyclic/joblight/subqueries/{corrbound_d_joblight_R250000,lpbound_joblight}_subqueries.csv`
(`reproduce.sh` writes both in its `accuracy_subq_joblight` step). If the CorrBound-d file
is missing, the script computes the estimates of the 696 subqueries with the Python path:
sqlparse, DuckDB statistics, the CompressedTensor GIP and the Berge LP, with the R=250000 pickles; the
result is cached in
`results/reproduced/evaluation_time/joblight/subqueries/corrbound_d_joblight_R250000_subqueries.csv`.
If the LpBound file is missing, LpBound's estimates come from
`results/paper/accuracy_acyclic/joblight/subqueries/lpbound_joblight_subqueries.csv`. TrueCard always
comes from `results/paper/accuracy_acyclic/joblight/subqueries/`.

Requirements for computing the CorrBound-d subquery estimates: `data/duckdb/joblight_duckdb.db` with the CorrBound
statistics tables, plus the pickles `dict_vectors_k_way_join_joblight_250000.pkl` and
`dict_vectors_two_way_join_joblight.pkl`, read from `--tensor-dir`, else from `output/tensor_objs/`.
`reproduce.sh` produces all of these.

## Running it

```bash
# connection (libpq variables; defaults: localhost / 5432 / imdb / OS user)
export PGHOST=localhost PGPORT=5433 PGUSER=postgres PGPASSWORD=corrbound PGDATABASE=imdblight

.venv/bin/python scripts/run_postgres_evaluation.py --quick          # 7 queries x 4 estimators x 1 run + Q68 plans
.venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3     # Fig 5 + Table 3: 70 q x 4 estimators x 3 runs
```

Equivalent: `.venv/bin/python -m benchmarks.experiments.evaluation_time ...` (same options, see `--help`).
For every run, query and estimator, the script builds one `Rows(alias ... #N)` hint per subquery
(`#N` = rounded estimate, at least 1; Postgres = no hints). It then executes
`SELECT COUNT(*) FROM ...` with `statement_timeout` = `--timeout` (600 s) and records the client
wall-clock time (planning + execution). A timed-out query is recorded
with Runtime = timeout and Status = timeout.

* **Resumable**: every execution is appended to `*_runs.csv` immediately. A re-run skips
  (estimator, query, run) triples that are already recorded. If the settings differ from the
  recorded ones (estimate files and checksums, server version, parallelism, memory, JIT), the
  script refuses to continue; `--fresh` starts over.
* **Checks**: first, `EXPLAIN` (serial) verifies that the full-query `Rows()` hint is applied
  (top join's Plan Rows = hinted value).
* **Order**: for every run and query, the estimators run back to back. Their order rotates, so
  no estimator is always first; the first execution after a query switch is slower for
  millisecond queries. Before timing, every pending query runs once with TrueCard hints to warm
  the cache (`--no-warmup` skips this).
* **Cache reset**: the script does not drop the OS page cache or restart the server between runs.
  `--reset-cache-cmd 'docker restart corrbound-pg13 && sleep 20'`
  (or env `CORRBOUND_PG_RESET_CACHE_CMD`) runs a command of your choice before each run.
* **Table 3**: for every query in `--plan-queries` (default 68) and parallelism `off` and `on`,
  the script runs `EXPLAIN (ANALYZE, FORMAT JSON)` plus `--plan-runs` timed executions (default
  `--num-runs`). It extracts the join order and the bottom-up join operators (`NL`,
  `HASH(<build side>)`, `MERGE`). A `p` prefix marks a join that runs in parallel workers on a
  divided input: a hash join that probes a Parallel Seq Scan, or a Parallel Hash Join.
* **Failed queries**: a query that fails with a database error (e.g. out of shared memory) is
  printed and recorded in `evaluation_failures.csv`, and the run continues; Table 3 runs as well.
  A failed execution is not written to `*_runs.csv`, so running the same command again (or
  `reproduce.sh --resume`) retries exactly the failed executions. After a lost connection
  (server restart or crash) the script reconnects, retrying for up to 5 minutes. Exit code 3 means
  that the script finished but some executions failed; `reproduce.sh` then marks the step as
  failed and does not skip it with `--resume`.

Session settings:
`work_mem = 2GB`, `effective_cache_size = 32GB`, `max_parallel_workers = 6`,
`max_parallel_workers_per_gather = 2` (PG13 default = "parallelism on"; 0 for "off"),
`jit = off` (`--jit on|server` to change), `enable_memoize = off` (PostgreSQL 13 has no Memoize;
`--memoize` keeps it). `shared_buffers = 4GB` and `max_worker_processes = 8` need a restart and
are set in `docker/postgres/postgresql.paper.conf`. `--analyze` re-runs ANALYZE on the six
JOBlight tables. The Docker init runs `VACUUM ANALYZE` once.

### Outputs (`results/reproduced/evaluation_time/joblight/`)

| file | content |
|---|---|
| `{truecardinality,corrbound_d,lpbound,postgres}_evaluation_time.csv` | QueryID, Runtime (mean over runs, s): input of Fig. 5 |
| `*_evaluation_time_runs.csv` | QueryID, Run, Runtime, Status, Load1 (1-min load average), Timestamp |
| `evaluation_run_info.json` | server settings and versions, estimate files and checksums, `uptime` samples, hint check, Fig. 5 bucket medians |
| `q68_plans.json`, `q68_plans.md` | Table 3: per estimator and parallelism: join order, operators, mean/median/min time of the timed runs, EXPLAIN ANALYZE times, per-join estimated vs. actual rows, the hints, the full plan JSON |
| `evaluation_failures.csv` | only if executions of the latest call failed: Method, QueryID, Run, Phase (`eval` or `plans parallel=off/on`), SQLSTATE, Error, Timestamp; failed Table 3 rows are also kept in `q68_plans.json` with an `error` field |
| `subqueries/corrbound_d_joblight_R250000_subqueries.csv` | the recomputed CorrBound-d subquery estimates |
| `*_parallel_off*` | the same, for `--parallel off` |

## Option A: Docker (PostgreSQL 13.14 + pg_hint_plan)

`docker/postgres/Dockerfile` starts from `postgres:13.14-bookworm` (PostgreSQL 13.14, Debian 12).
It builds pg_hint_plan from https://github.com/ossc-db/pg_hint_plan.git, tag `REL13_1_3_11` (= the head of the
`PG13` branch; build argument `PG_HINT_PLAN_REF`), with
PGXS, and appends `postgresql.paper.conf` to the configuration: pg_hint_plan in
`session_preload_libraries`, `shared_buffers = 4GB`, `work_mem = 2GB`,
`effective_cache_size = 32GB`, `max_worker_processes = 8`, `max_parallel_workers = 6`. On first
start, the init script `initdb/10-corrbound-imdb.sh` runs
`data/sql_scripts/postgres/imdb/load_imdb.sh`. That script creates the `imdb` database from the
CSVs mounted at `/data/imdb` (`schema.sql`, `imdb_create.sql`, `fkindexes.sql`, `VACUUM ANALYZE`)
and then the reduced copy `imdblight` (`CreateJOBLightDB.sql`).

```bash
# from the repository root; data/datasets/imdb holds the 21 IMDB CSVs (scripts/setup_data.sh)
docker build -t corrbound-pg13 docker/postgres
#   other pg_hint_plan tag or branch (default REL13_1_3_11): --build-arg PG_HINT_PLAN_REF=PG13
docker run -d --name corrbound-pg13 --shm-size=64g -p 127.0.0.1:5433:5432 \
  -e POSTGRES_PASSWORD=corrbound \
  -v "$(readlink -f data/datasets/imdb)":/data/imdb:ro \
  -v "$PWD/data/sql_scripts/postgres":/opt/corrbound/sql:ro \
  -v corrbound-pg13-data:/var/lib/postgresql/data \
  corrbound-pg13
docker logs -f corrbound-pg13        # wait for "CorrBound: IMDB loaded"
                                     # and "database system is ready to accept connections"

export PGHOST=localhost PGPORT=5433 PGUSER=postgres PGPASSWORD=corrbound PGDATABASE=imdblight
.venv/bin/python scripts/run_postgres_evaluation.py --quick
.venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3
```

Notes:
* The mounted files must be readable by the container's `postgres` user (uid 999). This holds for
  a fresh clone and download with umask 022. With umask 077, run
  `chmod -R a+rX data/sql_scripts/postgres "$(readlink -f data/datasets/imdb)"` first. The
  scripts stop with a clear message otherwise.
* `--shm-size=64g`: parallel hash joins allocate dynamic shared memory in `/dev/shm`. Docker's
  64 MB default makes them fail with "could not resize shared memory segment". The value is an
  upper limit of `/dev/shm`, not a reservation: memory is only used while a query needs it.
* Resources: about 20 GB in the data volume (`imdb` and `imdblight`, with indexes). At least
  16 GB RAM for the server is recommended (4 GB shared buffers, plus up to about 9 GB of shared memory for
  parallel hash joins with `work_mem = 2GB`).
  `CORRBOUND_CREATE_IMDBLIGHT=0` skips `imdblight`; then use `PGDATABASE=imdb`.
* The client can also run in another container. Put it on the same Docker network and set
  `PGHOST=corrbound-pg13 PGPORT=5432`.
* If `postgresql-server-dev-13` at the image's version is missing in `apt.postgresql.org`, the
  Dockerfile falls back to `apt-archive.postgresql.org` (`<codename>-pgdg-archive`).

## Option B: bare metal

Use PostgreSQL 13.14 with pg_hint_plan `REL13_1_3_11` and the settings of
`docker/postgres/postgresql.paper.conf`. If you have no such server, build one (about 2 min; needs
`gcc`, `make`, and the readline and zlib headers, e.g. `libreadline-dev zlib1g-dev`):

```bash
PG=$HOME/pg13                                   # install prefix and data directory
curl -LO https://ftp.postgresql.org/pub/source/v13.14/postgresql-13.14.tar.bz2
tar -xjf postgresql-13.14.tar.bz2
(cd postgresql-13.14 && ./configure --prefix="$PG" && make -j8 && make install)
git clone --depth 1 --branch REL13_1_3_11 https://github.com/ossc-db/pg_hint_plan.git
make -C pg_hint_plan USE_PGXS=1 PG_CONFIG="$PG/bin/pg_config" install

"$PG/bin/initdb" -D "$PG/data"
cat docker/postgres/postgresql.paper.conf >> "$PG/data/postgresql.conf"   # from the repository root
echo "port = 5433" >> "$PG/data/postgresql.conf"
"$PG/bin/pg_ctl" -D "$PG/data" -l "$PG/server.log" start
```

Then load IMDB (about 5 min, about 17 GB). The CSVs are in `data/datasets/imdb` after
`./reproduce.sh --setup-only`:

```bash
export PATH="$PG/bin:$PATH" PGHOST=localhost PGPORT=5433 PGUSER=$USER
CREATE_IMDBLIGHT=1 bash data/sql_scripts/postgres/imdb/load_imdb.sh data/datasets/imdb
```

(`imdb_create.sql` contains the placeholder `@IMDB_DIR@`, which `load_imdb.sh` substitutes;
psql does not expand variables inside `\copy`.) Then run `reproduce.sh` with
`PGHOST=localhost PGPORT=5433 PGUSER=$USER PGDATABASE=imdblight` (add `PGPASSWORD` if your server
needs one). With an existing server instead: the script runs `LOAD 'pg_hint_plan'`, so non-superusers
need pg_hint_plan in `session_preload_libraries` or `shared_preload_libraries`; `shared_buffers` and
`max_worker_processes` from `postgresql.paper.conf` need a restart.

This server does not start by itself after a reboot. Start it again (the data is kept, nothing is
reloaded) with `PG=$HOME/pg13; "$PG/bin/pg_ctl" -D "$PG/data" -l "$PG/server.log" start`, then
continue with `./reproduce.sh --resume` ([README](../README.md#long-and-unattended-runs)).
