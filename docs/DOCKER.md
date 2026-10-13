# Running CorrBound in Docker

The image is defined by `Dockerfile` (one stage, `python:3.11-bookworm`) and `docker-compose.yml`
(service `corrbound` for all experiments, plus an optional service `postgres` for Fig 5 / Table 3).
Inside the container, everything is run by the same master script as on bare metal, `./reproduce.sh`
(see `./reproduce.sh --help` and [RUNTIME_ESTIMATES.md](RUNTIME_ESTIMATES.md)).

> **Build the image on the machine that runs it.** The C++ LP timing runner
> (`src/corrbound/cpp_solver/corrbound_parallel`), the native pipeline (`src/corrbound/native`) and,
> optionally, kwisehash are compiled with `-march=native` during `docker compose build` (HiGHS and the
> LpFlow extension use generic flags). An image built on another CPU may fail with "Illegal
> instruction". The experiments need x86-64 with AVX2, because the native k-way kernels use 256-bit AVX
> intrinsics. On other CPUs, e.g. ARM / Apple Silicon (`python:3.11-bookworm` is then an arm64 image),
> `src/corrbound/native/build.sh` stops with a message and the image is built without the native
> library: `--figures-only` should work there, the other modes fail at the native steps. This is untested;
> on such a machine, running `--figures-only` on bare metal (Python only) is the safer choice. On macOS,
> `reproduce.sh` needs bash >= 4 and GNU coreutils (`brew install bash coreutils`, coreutils' `gnubin`
> first in `PATH`); with the system bash 3.2 it stops with that message.
>
> **Windows / Docker Desktop.** Clone with LF line endings (the repository's `.gitattributes` enforces
> them; with an older clone and `core.autocrlf=true` the shell scripts fail with
> `/usr/bin/env: 'bash\r'`). Run the commands from WSL2 or a Git Bash shell in the repository root.

The Dockerfile was validated statically; it was not built on the development machine (no access to
the Docker daemon):
- `docker compose config` accepts `docker-compose.yml`, with and without `CORRBOUND_IMDB_DIR` and the
  `postgres` profile;
- hadolint 2.12 reports only DL3008 (apt versions not pinned) for `Dockerfile`; for
  `docker/postgres/Dockerfile` it also reports DL3006 (the base image is a build argument,
  `PG_IMAGE`, default `postgres:13-bookworm`) and SC2086 (unquoted `$PG_VERSION` expansion inside the
  apt pin). The Python dependencies (`requirements.txt`), HiGHS (v1.7.2) and pg_hint_plan (`REL13_1_3_11`)
  are pinned; the base images and the apt/pip build tools follow their tags;
- the apt packages exist in Debian bookworm (cmake 3.25.1, g++ 12.2, git 2.39, curl 7.88, procps);
- the base image tags `python:3.11-bookworm` and `postgres:13-bookworm` exist on Docker Hub;
- every command the image runs was run on bare metal with the same inputs:
  - `pip install -r requirements.txt` with Debian's Python 3.11;
  - `scripts/build_cpp.sh` in a minimal environment (`env -i`, `PATH=/usr/bin:/bin`, Debian cmake 3.25.1): 119 s;
  - `src/corrbound/native/build.sh`, `scripts/setup_sketches.sh` without uv, and `./reproduce.sh`.

## What is where

| path in the container | contents | how it is provided |
|---|---|---|
| `/workspace` | the repository: sources, scripts, workloads, STATS/DBLP/MCV CSVs, `results/paper` | copied into the image (`.dockerignore` removes local state and build outputs) |
| `/workspace/.venv` | Python 3.11 venv, pinned `requirements.txt`, `corrbound` installed in editable mode | built into the image |
| `/workspace/third_party/HiGHS`, `.../corrbound_parallel/build`, `.../LpFlow/*.so`, `.../native/libcorrnative.so` | C/C++ builds | built into the image (`scripts/build_cpp.sh`, `src/corrbound/native/build.sh`) |
| `/data/imdb` | IMDB CSVs (JOBlight; 21 files, 3.7 GB) | named volume `imdb-csv`, filled on the first run by `scripts/setup_data.sh` (download of `https://event.cwi.nl/da/job/imdb.tgz`, 1.2 GB), **or** a bind mount of an existing copy: `CORRBOUND_IMDB_DIR=/abs/path` |
| `/workspace/data/duckdb` | DuckDB databases (JOBlight 4.0 GB, STATS 0.14 GB, SM 15 MB) | named volume `duckdb`, built on the first run |
| `/workspace/output` | tensor pickles, native blobs, LP JSONs, SM/sketch artifacts | bind mount `./output` |
| `/workspace/results`, `/workspace/figures`, `/workspace/tables`, `/workspace/logs` | results, generated PDFs/PNGs and `.tex`, logs | bind mounts of the checkout (visible on the host) |

The container runs as root, so the files it writes into the bind mounts belong to root. Afterwards, run
`sudo chown -R "$USER" results figures tables output logs` if needed.

## Commands (repository root)

```bash
# 1. build the image (~10 min: pip install, HiGHS clone + build, C++/Cython/native builds). GIT_COMMIT is
#    printed in every reproduce.sh log (the build context has no .git); it defaults to "unknown"
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose build
#    with the optional CorrBound-s dependencies (torch CPU + kwisehash; needed for --with-sketches/--full):
WITH_SKETCHES=1 GIT_COMMIT=$(git rev-parse --short HEAD) docker compose build

# 2. figures and tables from the shipped paper results (seconds)
docker compose run --rm corrbound ./reproduce.sh --figures-only

# 3. smoke test: STATS only, few queries (~9 min; results/quick, figures/quick, tables/quick)
docker compose run --rm corrbound ./reproduce.sh --quick

# 4. all core experiments: Fig 1, 2, 3 (pre-filtered), 4, Table 1, 2, optimized-vs-paper table (~1 h 29 min
#    on our 48-thread server; the first run also downloads IMDB and builds the DuckDB databases)
docker compose run --rm corrbound ./reproduce.sh --core
#    reuse an existing IMDB copy instead of downloading it:
CORRBOUND_IMDB_DIR=/abs/path/to/imdb_csv docker compose run --rm corrbound ./reproduce.sh --core
#    continue an interrupted run (skips the steps that already finished; the setup and build steps always
#    run, because the container's venv and symlinks are gone after --rm):
docker compose run --rm corrbound ./reproduce.sh --core --resume
```

`docker compose run --rm corrbound` with no command runs `./reproduce.sh --core`. Plain Docker works too:
`docker build -t corrbound .` and `docker run --rm -v corrbound-duckdb:/workspace/data/duckdb
-v corrbound-imdb:/data/imdb -v "$PWD/results:/workspace/results" ... corrbound --quick`. Here the
entrypoint passes arguments that start with `-` to `./reproduce.sh`. For a shell in the container:
`docker compose run --rm corrbound bash`.

The image has no LaTeX: `make_tables.py` writes the `.tex` tables and prints "pdflatex skipped", so
`tables/preview.pdf` is not built in Docker. Compile it on the host if you want it:
`cd tables && pdflatex preview.tex` (or `tables/paper`, `tables/quick`).

### Full run (`--full` = `--core --with-sketches --with-postgres`)

The PostgreSQL service loads IMDB from `/data/imdb` when it starts for the **first** time. The CSVs must
therefore be in the `imdb-csv` volume (or in `CORRBOUND_IMDB_DIR`) before that. If the load fails, remove
the half-initialized database with `docker volume rm <checkout-dir>_pgdata` (preferred) or
`docker compose down -v`: Compose prefixes volume names with the (lower-cased) name of the checkout
directory, e.g. `corrbound_pgdata` for a clone named `CorrBound`; `docker volume ls | grep pgdata` shows
it. `down -v` also deletes the other named volumes, including the DuckDB databases (`duckdb`), while the
`--resume` markers stay in the bind-mounted `logs/reproduce_state/`. `reproduce.sh --resume` handles
this: it rebuilds the statistics of a DB that has none and reruns everything downstream. Without
`--resume` everything is rebuilt anyway.

Both services decide their `/data/imdb` mount from `CORRBOUND_IMDB_DIR` separately, on every `docker
compose` command. If you use an existing IMDB copy, set the variable **for every command below**,
including `docker compose up -d postgres`: `export` it once in the shell, or put
`CORRBOUND_IMDB_DIR=/abs/path` in a `.env` file next to `docker-compose.yml`. Without it, `postgres`
initializes from the empty `imdb-csv` volume ("missing /data/imdb/aka_name.csv") and leaves a
half-initialized `pgdata` volume, and `--setup-only` downloads IMDB (1.2 GB) into that volume.

```bash
export CORRBOUND_IMDB_DIR=/abs/path/to/imdb_csv                       # optional (existing copy); see above
WITH_SKETCHES=1 GIT_COMMIT=$(git rev-parse --short HEAD) docker compose --profile postgres build   # both images
docker compose run --rm corrbound ./reproduce.sh --setup-only        # downloads IMDB into the volume, builds the DuckDB DBs
docker compose up -d postgres                                        # PostgreSQL 13 + pg_hint_plan, loads imdb + imdblight
docker compose logs -f postgres                                      # wait for "CorrBound: IMDB loaded" (10-20 min)
docker compose run --rm corrbound ./reproduce.sh --full              # ~3 h 45 min (Postgres evaluation ~1.9 h of it)
docker compose stop postgres
```

The `corrbound` service connects with `PGHOST=postgres PGPORT=5432 PGUSER=postgres PGPASSWORD=corrbound
PGDATABASE=imdblight` (set in `docker-compose.yml`). Right after the setup steps (before the
experiments), `reproduce.sh` checks the connection, the `title` table and `LOAD 'pg_hint_plan'`. The
PostgreSQL server is also reachable from the host, on the loopback interface only
(`127.0.0.1:5433`, `CORRBOUND_PG_PORT`), because the superuser password is the fixed `corrbound`. The paper's exact minor version is available with
`PG_IMAGE=postgres:13.14-bookworm docker compose --profile postgres build postgres`. Settings, plan
checks and the results measured on the development machine are in [POSTGRES.md](POSTGRES.md).

If the host checkout was created with umask 077, the `postgres` user in the container (uid 999) cannot
read the bind-mounted SQL scripts; the container log then says so. Run
`chmod -R a+rX data/sql_scripts/postgres` in that case, and also on `CORRBOUND_IMDB_DIR` if you use it.
In Docker mode, `reproduce.sh` makes the CSVs that `scripts/setup_data.sh` downloaded into the
`imdb-csv` volume world-readable (`chmod -R a+rX /data/imdb`; the download leaves the marker
`/data/imdb/.downloaded_by_setup_data`). It never changes the permissions of CSVs that it did not
download, i.e. of a `CORRBOUND_IMDB_DIR` bind mount or of a host directory mounted with plain `docker
run -v <dir>:/data/imdb` (your own files); it only prints a hint if some of them are not world-readable.

## Disk, memory and CPU

| item | size |
|---|---|
| image `corrbound:sigmod26` | ~2 GB (estimate: python:3.11-bookworm ~1 GB, venv ~0.5 GB, HiGHS/C++ builds ~0.1 GB); +0.8 GB with `WITH_SKETCHES=1` (torch CPU) |
| image `corrbound-pg13` | ~0.4 GB (estimate) |
| IMDB CSVs (`imdb-csv` volume) | 3.7 GB; plus 1.2 GB for `imdb.tgz` during the download (deleted after extraction) |
| DuckDB databases (`duckdb` volume) | 4.0 GB (JOBlight) + 0.14 GB (STATS) + 15 MB (SM) |
| temporary DB copy for the statistics timing | 4.0 GB in `output/tmp_statbuild` while `statistics_joblight` runs (deleted afterwards) |
| tensor pickles (`output/tensor_objs`, all ranks, both benchmarks) | 1.8 GB (JOBlight R=9M alone: 0.54 GB) |
| native blobs (all 14 ranks), LP JSONs, SM, sketches (`output/`) | 2.8 + 0.24 + 0.02 + 0.13 GB |
| PostgreSQL data (`pgdata` volume, `imdb` + `imdblight` with indexes) | ~20 GB |
| **total** | **~18 GB for `--core`; ~43 GB for `--full`** (images + volumes + outputs) |

Memory: `--quick` needs < 2 GB. `--core` peaks while it builds the JOBlight tensor pickles, at < 10 GB
RAM. 16 GB is enough for `--core`. `--full` also runs PostgreSQL with `shared_buffers = 4GB` and
`work_mem = 2GB` (`shm_size: 8g`): use at least 16 GB for PostgreSQL plus 10 GB for the other service, or
run them one after the other. Docker Desktop's default memory limit (2-8 GB) is too small. Raise it in the
settings.

CPU: the timing experiments (Table 1, the optimized path) use up to `min(24, nproc/2)` OpenMP threads for
the LP runner (`--threads N` to change). On a laptop the absolute times differ from the paper's server;
the paper-vs-reproduced comparison (`results/reproduced/COMPARISON.md`) shows how much.
