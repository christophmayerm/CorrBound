#!/usr/bin/env bash
# Prepare datasets and DuckDB databases for CorrBound experiments. Idempotent.
#
# Usage: scripts/setup_data.sh [--benchmarks "stats joblight"] [--force-db] [--skip-db] [-h|--help]
#   --benchmarks LIST  which benchmarks to prepare (default: "stats joblight")
#   --force-db         rebuild the DuckDB databases even if valid ones exist
#   --skip-db          only prepare CSVs/symlinks, do not build DuckDB databases
# Environment:
#   CORRBOUND_IMDB_DIR       existing directory with the IMDB CSVs (title.csv, cast_info.csv, ...);
#                            data/datasets/imdb becomes a symlink to it. If unset and no CSVs are
#                            present, the IMDB dump (imdb.tgz, 1.2 GB, 3.7 GB extracted) is downloaded.
#   IMDB_URLS                space-separated download URLs of imdb.tgz, tried in this order (default: the
#                            CWI original, then a copy at the University of Zurich). The download is
#                            verified with SHA-256; on a failed download or a mismatch the next URL is tried.
#   IMDB_SHA256              expected SHA-256 of imdb.tgz (default: the checksum of the CWI file)
#   CORRBOUND_DUCKDB_SRC_DIR optional directory with prebuilt {stats,joblight}_duckdb.db; used as a
#                            fast path (copied, never symlinked) if they open with the installed DuckDB.
#   CORRBOUND_UCI_SKETCH_DIR optional source of the UCISketch per-query CSVs (shipped in
#                            output/uci_sketches_precomputed/; only needed if those are missing).
#   PYTHON                   python to use (default <repo>/.venv/bin/python)
# Steps: (a) lowercase STATS CSV symlinks, (b) IMDB CSVs, (c) UCISketch CSVs,
#        (d) data/duckdb/<benchmark>_duckdb.db via scripts/build_duckdb.py (DatabaseManager).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
# imdb.tgz of the Join Order Benchmark: the original at CWI, then an identical copy (University of Zurich)
IMDB_URLS="${IMDB_URLS:-${IMDB_URL:-https://event.cwi.nl/da/job/imdb.tgz https://seafile.ifi.uzh.ch/f/adf40e809b1d413b88d8/?dl=1}}"
IMDB_SHA256="${IMDB_SHA256:-25f9d893c54f903366e0c263f88db0d429dbc2b159d4987ebc1e203242a7e988}"
BENCHMARKS="stats joblight"
FORCE_DB=""
SKIP_DB=0

while [ $# -gt 0 ]; do
  case "$1" in
    --benchmarks) BENCHMARKS="$2"; shift ;;
    --force-db) FORCE_DB="--force" ;;
    --skip-db) SKIP_DB=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

CALLER_PWD="$PWD"
# directory variables: a relative path means relative to the caller's directory (this script cd's to the repo root)
for _v in CORRBOUND_DUCKDB_SRC_DIR CORRBOUND_UCI_SKETCH_DIR; do
  if [ -n "${!_v:-}" ] && [[ "${!_v}" != /* ]]; then printf -v "$_v" '%s' "$CALLER_PWD/${!_v}"; fi
done
cd "$REPO_ROOT"
DATASETS="$REPO_ROOT/data/datasets"
mkdir -p "$REPO_ROOT/logs" "$REPO_ROOT/data/duckdb"
log() { echo "[setup_data] $*"; }

# (a) STATS: DatabaseManager loads <relation>.lower().csv -> lowercase symlinks for camelCase files
for f in "$DATASETS"/stats/*.csv; do
  [ -L "$f" ] && continue
  base="$(basename "$f")"; lower="$(echo "$base" | tr '[:upper:]' '[:lower:]')"
  if [ "$base" != "$lower" ] && [ "$(readlink "$DATASETS/stats/$lower" 2>/dev/null)" != "$base" ]; then
    ln -sfn "$base" "$DATASETS/stats/$lower"
    log "stats: $lower -> $base"
  fi
done

# (b) IMDB CSVs (JOBlight)
if [[ " $BENCHMARKS " == *" joblight "* ]]; then
  IMDB="$DATASETS/imdb"
  if [ -n "${CORRBOUND_IMDB_DIR:-}" ]; then
    # resolve relative paths against the caller's directory (the symlink must be absolute)
    CORRBOUND_IMDB_DIR="$(cd "$CALLER_PWD" && realpath -m -- "$CORRBOUND_IMDB_DIR")"
    [ -f "$CORRBOUND_IMDB_DIR/title.csv" ] || { echo "CORRBOUND_IMDB_DIR=$CORRBOUND_IMDB_DIR has no title.csv" >&2; exit 1; }
    if [ -L "$IMDB" ] || [ ! -e "$IMDB" ]; then
      [ "$(readlink "$IMDB" 2>/dev/null)" = "$CORRBOUND_IMDB_DIR" ] || ln -sfn "$CORRBOUND_IMDB_DIR" "$IMDB"
      log "imdb: $IMDB -> $CORRBOUND_IMDB_DIR"
    else
      log "imdb: $IMDB is a real directory, keeping it (CORRBOUND_IMDB_DIR ignored)"
    fi
  elif [ -f "$IMDB/title.csv" ]; then
    log "imdb: CSVs present in $IMDB"
  else
    mkdir -p "$IMDB"
    tgz="$IMDB/imdb.tgz"
    tgz_ok() { [ -f "$tgz" ] && echo "$IMDB_SHA256  $tgz" | sha256sum -c --status -; }
    if tgz_ok; then
      log "imdb: $tgz already downloaded (SHA-256 ok)"
    else
      rm -f "$tgz"
      for url in $IMDB_URLS; do
        log "imdb: downloading $url (1.2 GB) ..."
        if ! curl -fL --retry 3 --retry-delay 10 --connect-timeout 30 -o "$tgz" "$url"; then
          log "imdb: download from $url failed"
        elif ! tgz_ok; then
          log "imdb: SHA-256 of the file from $url is $(sha256sum "$tgz" | cut -d' ' -f1), expected $IMDB_SHA256"
        else
          log "imdb: SHA-256 ok ($IMDB_SHA256)"
          break
        fi
        rm -f "$tgz"
      done
      if [ ! -f "$tgz" ]; then
        echo "[setup_data] imdb: no verified imdb.tgz from: $IMDB_URLS" >&2
        echo "[setup_data] download it by hand (SHA-256 $IMDB_SHA256), extract it and set" \
             "CORRBOUND_IMDB_DIR to the directory with the CSVs" >&2
        exit 1
      fi
    fi
    tar xzf "$tgz" -C "$IMDB"
    rm -f "$tgz"
    # marker: these CSVs were downloaded by this script (reproduce.sh in Docker may then make them
    # world-readable for the postgres service; it never touches CSVs that someone else put there)
    touch "$IMDB/.downloaded_by_setup_data"
  fi
  for t in cast_info movie_companies movie_info_idx movie_keyword title movie_info; do
    [ -f "$IMDB/$t.csv" ] || { echo "missing $IMDB/$t.csv" >&2; exit 1; }
  done
fi

# (c) UCISketch per-query estimates (third-party estimator; shipped with the repo)
UCI="$REPO_ROOT/output/uci_sketches_precomputed"
mkdir -p "$UCI"
if [ -n "${CORRBOUND_UCI_SKETCH_DIR:-}" ]; then
  cp -n "$CORRBOUND_UCI_SKETCH_DIR"/*.csv "$UCI"/ 2>/dev/null || true
fi
log "uci sketches: $(find "$UCI" -maxdepth 1 -name '*.csv' | wc -l) CSV files in $UCI"

# (d) DuckDB databases (base relations only; statistics tables are built by the experiments)
if [ "$SKIP_DB" = 0 ]; then
  [ -x "$PYTHON" ] || { echo "python not found: $PYTHON (run scripts/setup_env.sh first)" >&2; exit 1; }
  for b in $BENCHMARKS; do
    COPY=()
    if [ -n "${CORRBOUND_DUCKDB_SRC_DIR:-}" ] && [ -f "$CORRBOUND_DUCKDB_SRC_DIR/${b}_duckdb.db" ]; then
      COPY=(--copy-from "$CORRBOUND_DUCKDB_SRC_DIR/${b}_duckdb.db")
    fi
    "$PYTHON" scripts/build_duckdb.py --benchmark "$b" $FORCE_DB "${COPY[@]}" \
      --timing-json "$REPO_ROOT/logs/duckdb_build_${b}.json"
  done
fi
log "done"
