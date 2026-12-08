# Running CorrBound in Docker

The image is defined by `Dockerfile` (one stage, `python:3.11-bookworm`) and `docker-compose.yml`
(service `corrbound` for all experiments, plus service `postgres` for Fig 5 / Table 3).
Inside the container, everything is run by the same master script as on bare metal, `./reproduce.sh`
(see `./reproduce.sh --help` and [README.md](../README.md)).

> **Build the image on the machine that runs it.** The C++ LP timing runner
> (`src/corrbound/cpp_solver/corrbound_parallel`), the native pipeline (`src/corrbound/native`) and
> kwisehash are compiled with `-march=native` during `docker compose build` (HiGHS and the LpFlow
> extension use generic flags). An image built on another CPU may fail with "Illegal instruction".
> The native k-way kernels need x86-64 with AVX2; on other CPUs the image is built without
> `libcorrnative.so`, which `reproduce.sh` does not use. On macOS (bare metal), `reproduce.sh` needs
> bash >= 4 and GNU coreutils (`brew install bash coreutils`, coreutils' `gnubin` first in `PATH`).
>
> **Windows / Docker Desktop.** Clone with LF line endings (the repository's `.gitattributes` enforces
> them; with an older clone and `core.autocrlf=true` the shell scripts fail with
> `/usr/bin/env: 'bash\r'`). Run the commands from WSL2 or a Git Bash shell in the repository root.

Pinned versions: the Python dependencies (`requirements.txt`, including DuckDB 0.10.1), HiGHS 1.7.2,
PostgreSQL 13.14 (`postgres:13.14-bookworm`) and pg_hint_plan (`REL13_1_3_11`).

## What is where

| path in the container | contents | how it is provided |
|---|---|---|
| `/workspace` | the repository: sources, scripts, workloads, STATS/DBLP/MCV CSVs, `results/paper` | copied into the image (`.dockerignore` removes local state and build outputs) |
| `/workspace/.venv` | Python 3.11 venv, pinned `requirements.txt`, `corrbound` installed in editable mode, torch CPU + kwisehash (CorrBound-s) | built into the image |
| `/workspace/third_party/HiGHS`, `.../corrbound_parallel/build`, `.../LpFlow/*.so`, `.../native/libcorrnative.so` | C/C++ builds | built into the image (`scripts/build_cpp.sh`, `src/corrbound/native/build.sh`) |
| `/data/imdb` | IMDB CSVs (JOBlight; 21 files, 3.7 GB) | named volume `imdb-csv`, filled on the first run by `scripts/setup_data.sh` (download of `imdb.tgz`, 1.2 GB, from CWI or the copy at the University of Zurich, verified with SHA-256; see the README), **or** a bind mount of an existing copy: `CORRBOUND_IMDB_DIR=/abs/path` |
| `/workspace/data/duckdb` | DuckDB databases (JOBlight, STATS, SM) | named volume `duckdb`, built on the first run |
| `/workspace/output` | tensor pickles, LP JSONs, SM/sketch artifacts | bind mount `./output` |
| `/workspace/results`, `/workspace/figures`, `/workspace/tables`, `/workspace/logs` | results, generated PDFs/PNGs and `.tex`, logs | bind mounts of the checkout (visible on the host) |

The container runs as root, so the files it writes into the bind mounts belong to root. Afterwards, run
`sudo chown -R "$USER" results figures tables output logs` if needed.

## Commands (repository root)

The PostgreSQL service loads IMDB from `/data/imdb` when it starts for the **first** time, so the CSVs
must be in the `imdb-csv` volume (or in `CORRBOUND_IMDB_DIR`) before that. Hence the order:

```bash
export CORRBOUND_IMDB_DIR=/abs/path/to/imdb_csv                       # optional (existing copy); see below
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose --profile postgres build   # both images
docker compose run --rm corrbound ./reproduce.sh --setup-only        # downloads IMDB into the volume, builds the DuckDB DBs
docker compose up -d postgres                                        # PostgreSQL 13.14 + pg_hint_plan, loads imdb + imdblight
docker compose logs -f postgres                                      # wait for "CorrBound: IMDB loaded"
docker compose run --rm corrbound ./reproduce.sh --quick             # optional smoke test (STATS only)
docker compose run --rm corrbound ./reproduce.sh                     # all experiments
docker compose stop postgres
```

`GIT_COMMIT` is printed in every `reproduce.sh` log (the build context has no `.git`); it defaults to
"unknown". The image includes the CorrBound-s dependencies (`WITH_SKETCHES=1`, the default).
`docker compose run --rm corrbound` with no command runs `./reproduce.sh`. To continue an interrupted
run, add `--resume` (it skips the steps that already finished; the setup and build steps always run,
because the container's venv and symlinks are gone after `--rm`). For a shell in the container:
`docker compose run --rm corrbound bash`. With plain `docker run`, the entrypoint passes arguments
that start with `-` to `./reproduce.sh`.

Both services decide their `/data/imdb` mount from `CORRBOUND_IMDB_DIR` separately, on every `docker
compose` command. If you use an existing IMDB copy, set the variable **for every command**, including
`docker compose up -d postgres`: `export` it once in the shell, or put `CORRBOUND_IMDB_DIR=/abs/path` in
a `.env` file next to `docker-compose.yml`. Without it, `postgres` initializes from the empty `imdb-csv`
volume ("missing /data/imdb/aka_name.csv") and leaves a half-initialized `pgdata` volume.

If the IMDB load fails, remove the half-initialized database with `docker volume rm <checkout-dir>_pgdata`
(preferred) or `docker compose down -v`: Compose prefixes volume names with the (lower-cased) name of the
checkout directory; `docker volume ls | grep pgdata` shows it. `down -v` also deletes the other named
volumes, including the DuckDB databases (`duckdb`); `reproduce.sh` rebuilds them.

The `corrbound` service connects with `PGHOST=postgres PGPORT=5432 PGUSER=postgres PGPASSWORD=corrbound
PGDATABASE=imdblight` (set in `docker-compose.yml`). Right after the setup steps, `reproduce.sh` checks
the connection, the `title` table and `LOAD 'pg_hint_plan'`. The PostgreSQL server is also reachable
from the host, on the loopback interface only (`127.0.0.1:5433`, `CORRBOUND_PG_PORT`), because the
superuser password is the fixed `corrbound`. Settings and plan checks: [POSTGRES.md](POSTGRES.md).

If the host checkout was created with umask 077, the `postgres` user in the container (uid 999) cannot
read the bind-mounted SQL scripts; the container log then says so. Run
`chmod -R a+rX data/sql_scripts/postgres` in that case, and also on `CORRBOUND_IMDB_DIR` if you use it.
In Docker mode, `reproduce.sh` makes the CSVs that `scripts/setup_data.sh` downloaded into the
`imdb-csv` volume world-readable. It never changes the permissions of CSVs that it did not download
(a `CORRBOUND_IMDB_DIR` bind mount); it only prints a hint if some of them are not world-readable.

The image has no LaTeX: `make_tables.py` writes the `.tex` tables and prints "pdflatex skipped".
Compile `tables/preview.tex` on the host if you want the PDF.

## Long and unattended runs

Commands (tmux, nohup, `--resume`): [README, "Long and unattended runs"](../README.md#long-and-unattended-runs).
Docker specifics:

- `docker compose run` allocates a pseudo-TTY when a terminal is attached; under `nohup` (no terminal)
  pass `-T`. The output of `docker compose run --rm -T ...` goes to the nohup file; `reproduce.sh` also
  writes its log and summary to `logs/` (bind mount).
- Stop a background run: `tmux attach -t corrbound` and Ctrl-C, or `docker ps` (the container is named
  `<checkout-dir>-corrbound-run-<id>`) and `docker stop <container>`. The step that was running counts
  as not finished.
- `--rm` removes the container when it ends, and a reboot kills it. Everything `--resume` needs is
  outside the container: `results/`, `output/` and `logs/` (including the step markers in
  `logs/reproduce_state/`) are bind mounts of the checkout, the DuckDB databases and the IMDB CSVs are
  in the named volumes `duckdb` and `imdb-csv`, the PostgreSQL database in `pgdata`. The venv and the
  C/C++ builds are part of the image.
- The `postgres` service does not start by itself after a reboot or a restart of the Docker daemon:
  start it with `docker compose up -d postgres`. Its data is kept, IMDB is not loaded again. Check with
  `docker compose ps` and `docker compose logs --tail 20 postgres` ("database system is ready to accept
  connections") or `docker compose exec postgres pg_isready -U postgres`.
- If `CORRBOUND_IMDB_DIR` is used, set it again in the new shell (or use `.env`, see above).

## Disk, memory and CPU

| item | size |
|---|---|
| IMDB CSVs (`imdb-csv` volume) | 3.7 GB; plus 1.2 GB for `imdb.tgz` during the download |
| DuckDB databases (`duckdb` volume) | about 4 GB |
| tensor pickles, LP JSONs, SM, sketches (`output/`) | a few GB |
| PostgreSQL data (`pgdata` volume, `imdb` + `imdblight` with indexes) | about 20 GB |

Plan for roughly 45 GB in total (images, volumes and outputs). `--quick` needs < 2 GB RAM; the full run
needs about 10 GB for the `corrbound` service, plus at least 16 GB for PostgreSQL (`shared_buffers =
4GB`, `work_mem = 2GB`). Docker Desktop's default memory limit is too small; raise it
in the settings.

The `postgres` service sets `shm_size: 64g`, the upper limit of its `/dev/shm`, where parallel hash
joins allocate dynamic shared memory. It is not reserved; memory is only used while a query needs it.
To change it, set `CORRBOUND_PG_SHM_SIZE` (environment or `.env`), e.g.
`CORRBOUND_PG_SHM_SIZE=32g docker compose up -d postgres`; for an existing container this recreates it,
and the `pgdata` volume keeps the database.

CPU: the LP timing runner uses OpenMP threads (`--threads N` to change). Absolute times depend on the
machine.
