#!/bin/bash
# Runs once, on the first container start with an empty data directory (hook of the official
# postgres image; the temporary server listens on the local socket only).
# Creates the database imdb from the IMDB CSVs in $IMDB_DIR and, as in the paper, the reduced
# copy imdblight (CreateJOBLightDB.sql) used for the JOBlight runs. ~10-20 min, ~20 GB.
set -euo pipefail

IMDB_DIR="${IMDB_DIR:-/data/imdb}"
SQL_DIR="${CORRBOUND_SQL_DIR:-/opt/corrbound/sql}/imdb"

SQL_ROOT="${CORRBOUND_SQL_DIR:-/opt/corrbound/sql}"
# A checkout made with umask 077 has 0700 directories: then the postgres user (uid 999) cannot even
# look inside the bind mount, and load_imdb.sh would look "missing" although the mount is right.
if { [ -d "$SQL_ROOT" ] && { [ ! -x "$SQL_ROOT" ] || [ ! -r "$SQL_ROOT" ]; }; } \
   || { [ -d "$SQL_DIR" ] && { [ ! -x "$SQL_DIR" ] || [ ! -r "$SQL_DIR" ]; }; } \
   || { [ -f "$SQL_DIR/load_imdb.sh" ] && [ ! -r "$SQL_DIR/load_imdb.sh" ]; }; then
    echo "CorrBound: $SQL_DIR is not readable by $(id -un) (uid $(id -u)); on the host run" \
         "chmod -R a+rX data/sql_scripts/postgres <IMDB CSV dir>" >&2
    exit 1
fi
if [ ! -f "$SQL_DIR/load_imdb.sh" ]; then
    echo "CorrBound: $SQL_DIR/load_imdb.sh not found - mount the repository's data/sql_scripts/postgres" \
         "at ${CORRBOUND_SQL_DIR:-/opt/corrbound/sql} (see docs/POSTGRES.md)" >&2
    exit 1
fi

export PGUSER="${POSTGRES_USER:-postgres}"
CREATE_IMDBLIGHT="${CORRBOUND_CREATE_IMDBLIGHT:-1}" IMDB_DB=imdb bash "$SQL_DIR/load_imdb.sh" "$IMDB_DIR"
echo "CorrBound: IMDB loaded"
