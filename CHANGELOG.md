# Changelog

## 2026-12-08

Changes requested in the artifact evaluation.

### PostgreSQL shared memory and failed queries (Fig 5, Table 3)

- `docker-compose.yml`: the `/dev/shm` limit of the `postgres` service is now 64 GB (was 8 GB). It is
  an upper limit, not a reservation. `CORRBOUND_PG_SHM_SIZE` changes it, e.g.
  `CORRBOUND_PG_SHM_SIZE=32g docker compose up -d postgres`. The `docker run` example in
  `docs/POSTGRES.md` uses `--shm-size=64g`.
- `scripts/run_postgres_evaluation.py` no longer stops at the first query that fails with a database
  error. The failed execution is printed and recorded in
  `results/reproduced/evaluation_time/joblight/evaluation_failures.csv` (estimator, query, run, phase,
  SQLSTATE, error message), and the run continues with the next execution. Table 3 is produced even
  if executions of Fig 5 failed, and a failed Table 3 row is marked as failed.
- `README.md`: the memory requirement is now 32 GB (4 GB shared buffers and up to about 9 GB of shared
  memory for parallel hash joins in PostgreSQL, about 10 GB for the other experiments).
- After a lost connection (server restart or crash) the script reconnects, retrying for up to 5 minutes.
- If executions failed, the step ends with exit code 3 and `reproduce.sh` reports it as failed, with
  the path of the failures file. `./reproduce.sh --resume` then retries only the failed executions.
- `scripts/make_figures.py` draws Fig 5 from the queries that have a runtime for all four estimators
  and prints the queries left out; `scripts/make_tables.py` shows a failed Table 3 row as "failed".

Files: `docker-compose.yml`, `docker/postgres/Dockerfile`, `benchmarks/experiments/evaluation_time.py`,
`benchmarks/experiments/utils/postgres_utils.py`, `reproduce.sh`, `scripts/make_figures.py`,
`scripts/make_tables.py`, `docs/POSTGRES.md`, `docs/DOCKER.md`.

### IMDB dataset: second download source and checksums

- `scripts/setup_data.sh` downloads `imdb.tgz` from <https://event.cwi.nl/da/job/imdb.tgz> and, if
  that fails, from an identical copy at the University of Zurich,
  <https://seafile.ifi.uzh.ch/f/adf40e809b1d413b88d8/?dl=1>. `IMDB_URLS` replaces the list of sources.
- The download is verified before it is extracted:
  `SHA-256 (imdb.tgz) = 25f9d893c54f903366e0c263f88db0d429dbc2b159d4987ebc1e203242a7e988`.
  On a failed download or a checksum mismatch the next source is tried; if no source gives a verified
  file, the script stops and prints the checksum and how to provide the CSVs by hand.
- New file `data/datasets/imdb_csv.sha256` with the SHA-256 checksums of the 21 extracted CSVs, to
  verify an existing copy: `(cd /path/to/imdb_csv && sha256sum -c /path/to/CorrBound/data/datasets/imdb_csv.sha256)`.

Files: `scripts/setup_data.sh`, `data/datasets/imdb_csv.sha256`, `README.md` (Section 1, "IMDB
dataset"), `docs/DOCKER.md`, `THIRD_PARTY_NOTICES.md`.

### Unattended runs

- `README.md`, new subsection "Long and unattended runs" in Section 2: running in the background with
  `tmux` or `nohup` (`docker compose run --rm -T` when there is no terminal), following the log,
  starting PostgreSQL again after an interruption or reboot, and continuing with `--resume`.
- `docs/DOCKER.md`, new section "Long and unattended runs": stopping a background run, what is kept
  when a container is removed or the machine reboots, and how to check that PostgreSQL is ready.
- `docs/POSTGRES.md`, Option B: starting the bare-metal server again after a reboot.

Files: `README.md`, `docs/DOCKER.md`, `docs/POSTGRES.md`, `docker-compose.yml` (usage comments).
