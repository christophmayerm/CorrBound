#!/bin/bash
# Create and load the IMDB database for the PostgreSQL experiments (JOB / JOBlight).
#
#   bash data/sql_scripts/postgres/imdb/load_imdb.sh [IMDB_CSV_DIR]
#
# IMDB_CSV_DIR (default $IMDB_DIR, else data/datasets/imdb) must contain the 21 CSVs of
# https://event.cwi.nl/da/job/imdb.tgz. Connection: libpq env vars (PGHOST, PGPORT, PGUSER,
# PGPASSWORD); the role must be allowed to CREATE DATABASE.
# Env: IMDB_DB (default imdb), CREATE_IMDBLIGHT=1 also creates imdblight (the paper's reduced
# JOBlight copy, CreateJOBLightDB.sql; needs IMDB_DB=imdb and roughly doubles the disk use).
# Used by docker/postgres/initdb/10-corrbound-imdb.sh. Takes ~10-20 min.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
IMDB_DIR="${1:-${IMDB_DIR:-$REPO/data/datasets/imdb}}"
IMDB_DIR="$(cd "$IMDB_DIR" && pwd -P)"
DB="${IMDB_DB:-imdb}"
PSQL=(psql -X -q -v ON_ERROR_STOP=1)

for t in aka_name aka_title cast_info char_name comp_cast_type company_name company_type complete_cast \
         info_type keyword kind_type link_type movie_companies movie_info movie_info_idx movie_keyword \
         movie_link name person_info role_type title; do
    [ -f "$IMDB_DIR/$t.csv" ] || { echo "missing $IMDB_DIR/$t.csv" >&2; exit 1; }
    [ -r "$IMDB_DIR/$t.csv" ] || { echo "$IMDB_DIR/$t.csv is not readable by $(id -un) (chmod -R a+rX the CSV directory)" >&2; exit 1; }
done
case "$IMDB_DIR" in *"#"*|*"'"*) echo "IMDB_DIR must not contain # or '" >&2; exit 1;; esac

t0=$(date +%s)
echo "[imdb] creating database $DB from $IMDB_DIR"
"${PSQL[@]}" -d postgres -c "CREATE DATABASE $DB"
"${PSQL[@]}" -d "$DB" -f "$HERE/schema.sql"
sed "s#@IMDB_DIR@#${IMDB_DIR}#g" "$HERE/imdb_create.sql" | "${PSQL[@]}" -d "$DB"
echo "[imdb] loaded CSVs ($(( $(date +%s) - t0 )) s); creating indexes"
"${PSQL[@]}" -d "$DB" -f "$HERE/fkindexes.sql"
"${PSQL[@]}" -d "$DB" -c "CREATE EXTENSION IF NOT EXISTS pg_hint_plan" \
    || echo "[imdb] note: CREATE EXTENSION pg_hint_plan failed (Rows() hints still work if the library is preloaded)"
"${PSQL[@]}" -d "$DB" -c "VACUUM ANALYZE"
echo "[imdb] $DB ready ($(( $(date +%s) - t0 )) s)"

if [ "${CREATE_IMDBLIGHT:-0}" = "1" ]; then
    if [ "$DB" != "imdb" ]; then
        echo "[imdb] CREATE_IMDBLIGHT needs IMDB_DB=imdb (CreateJOBLightDB.sql uses TEMPLATE imdb)" >&2
        exit 1
    fi
    "${PSQL[@]}" -d postgres -f "$HERE/CreateJOBLightDB.sql"
    "${PSQL[@]}" -d imdblight -c "VACUUM ANALYZE"
    echo "[imdb] imdblight ready ($(( $(date +%s) - t0 )) s)"
fi
