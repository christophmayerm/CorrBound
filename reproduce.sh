#!/usr/bin/env bash
# CorrBound (SIGMOD 2026) -- master reproduction script: build -> data -> experiments -> figures/tables.
#
# Usage: ./reproduce.sh [MODE] [OPTIONS]            (run from anywhere; it cd's to the repo root)
#
# Modes (default: --core)
#   --figures-only   regenerate the figures and LaTeX tables from the shipped paper results
#                    (results/paper -> figures/paper/, tables/paper/) and, if <results-dir> holds
#                    results, also from those (-> figures/, tables/, <results-dir>/COMPARISON.md). Seconds.
#   --quick          smoke test, STATS only, few queries: env, data, C++ builds, statistics, tensors for
#                    R=15000 only, accuracy (5 queries), cyclic SM (10 queries), Fig 3 (5x10k),
#                    LP export + C++ timing (3 queries), native parity + optimized path, figures/tables.
#                    ~9 min. Writes to results/quick (figures/quick, tables/quick), NOT results/reproduced.
#   --core           everything behind Fig 1, Fig 2, Fig 4, Table 1, Table 2 and the optimized-vs-paper
#                    table, both benchmarks, all ranks (+ Fig 3 pre-filtered, which needs no torch). ~1 h 29 min.
#   --full           --core --with-sketches --with-postgres. ~3 h 45 min (PostgreSQL evaluation ~1.9 h).
#   --setup-only     env + data (IMDB download, DuckDB databases) + C++ builds only.
#
# Options
#   --with-sketches      add CorrBound-s (Fig 1 sketch boxes, Table 1/2 rows). Needs torch + kwisehash,
#                        installed by scripts/setup_sketches.sh (run automatically unless --skip-setup).
#   --with-postgres      add Fig 5 / Table 3. Needs a reachable PostgreSQL with pg_hint_plan and the IMDB
#                        database: env PGHOST PGPORT PGUSER PGPASSWORD PGDATABASE (docs/POSTGRES.md). The
#                        connection is checked right after the setup steps, before the experiments.
#   --skip-setup         skip setup_env / setup_data / build_cpp / native build (already done).
#   --skip-tensors       reuse the tensor pickles in --tensor-dir instead of rebuilding them. Only valid
#                        if the DuckDB statistics were NOT rebuilt since the pickles were built (pickle rows
#                        are addressed by the MCV/histogram ids of the statistics build they were made from).
#   --rebuild-statistics rebuild the statistics tables IN data/duckdb/<bench>_duckdb.db (default: only
#                        when they are missing; otherwise the statistics build is only timed, on a copy).
#                        Everything downstream (tensors, native blobs, LP exports) is then rebuilt too.
#   --results-dir DIR    default results/reproduced (results/quick for --quick); must be inside the repo, and
#                        not results/paper or the authors' snapshot results/authors_run_* (read-only).
#   --tensor-dir DIR     tensor pickles (default output/tensor_objs). With another directory the native parity
#                        step is left out (parity_check reads output/tensor_objs only).
#   --threads N          OpenMP threads of the timed LP runner and of the optimized (native) path
#                        (default min(24, nproc/2) for the LP runner, min(8, nproc/2) for the native path).
#   --jobs N             parallel compile jobs (default min(nproc, 8, available RAM / 0.5 GB); each HiGHS
#                        compile job takes up to ~0.4 GB).
#   --resume             skip steps that finished OK in an earlier run with the same results dir, unless
#                        one of their upstream steps ran again since (markers in logs/reproduce_state/);
#                        the setup_* and build_* steps (idempotent, seconds when done) and the figure/table
#                        steps always run, and so does a statistics step that builds the statistics IN the
#                        DB (DB without statistics, or --rebuild-statistics), with everything downstream.
#   --keep-going         (default) a failed step only skips the steps that depend on it; the figure/table/
#                        comparison steps then warn that they may show files of an earlier run.
#   --stop-on-error      stop at the first failed step.
#   --dry-run            print the plan (steps, estimated durations, commands) and exit. The estimates are
#                        the measured step times on our host (docs/RUNTIME_ESTIMATES.md).
#   -h, --help
#
# Needs bash >= 4 and GNU coreutils (macOS: brew install bash coreutils).
# Environment: PYTHON = an interpreter that already has the requirements (default .venv/bin/python; a bare
# Python 3.11 given as PYTHON is used as BASE_PYTHON instead); BASE_PYTHON = the Python 3.11 with which
# scripts/setup_env.sh creates .venv when uv is not installed. Relative paths in CORRBOUND_IMDB_DIR,
# CORRBOUND_DUCKDB_SRC_DIR, CORRBOUND_UCI_SKETCH_DIR, HIGHS_ROOT and KWISEHASH_SRC are resolved against the
# directory reproduce.sh is called from.
# Order of dependencies (do not reorder): statistics -> tensor pickles -> estimators (accuracy, GIP timing)
# -> native blobs (export_blobs) -> LP JSON exports -> LP timings -> optimized path -> figures/tables.
# Every step is idempotent. Log: logs/reproduce_<mode>_<timestamp>.log (+ .summary.tsv).
# Durations: docs/RUNTIME_ESTIMATES.md. Docker: docs/DOCKER.md.
if [ -z "${BASH_VERSINFO:-}" ] || [ "${BASH_VERSINFO[0]}" -lt 4 ]; then
  echo "reproduce.sh: needs bash >= 4 (this is ${BASH_VERSION:-not bash}). macOS: 'brew install bash coreutils'," \
       "then run it with that bash and GNU coreutils first in PATH (or use Docker)." >&2
  exit 2
fi
if ! realpath -m / >/dev/null 2>&1; then
  echo "reproduce.sh: needs GNU coreutils ('realpath -m'). macOS: 'brew install coreutils' and put" \
       "\$(brew --prefix)/opt/coreutils/libexec/gnubin first in PATH (or use Docker)." >&2
  exit 2
fi
set -uo pipefail
# The whole script is one brace group: bash reads it completely before executing anything, so editing
# (or git-pulling) reproduce.sh while a long run is in progress cannot corrupt that run.
{

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Path variables read by the setup/build scripts are resolved against the caller's directory, as when those
# scripts are run directly: every step runs from the repo root, where a relative path would mean something else.
for _v in CORRBOUND_IMDB_DIR CORRBOUND_IMDB_CACHE CORRBOUND_DUCKDB_SRC_DIR CORRBOUND_UCI_SKETCH_DIR HIGHS_ROOT \
          KWISEHASH_SRC PYTHON; do
  _val="${!_v:-}"
  [ -n "$_val" ] || continue
  case "$_val" in /*) continue ;; esac
  # PYTHON may be a command name on PATH (python3.11): only a value with a '/' is a path
  if [ "$_v" = PYTHON ] && [[ "$_val" != */* ]]; then continue; fi
  export "$_v=$(realpath -m -s -- "$_val")"   # -s: keep symlinks (a venv python is one)
done
unset _v _val
cd "$REPO_ROOT" || exit 2

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$REPO_ROOT/reproduce.sh"; }

# ------------------------------------------------------------------------------------------------ args
MODE=""
WITH_SKETCHES=0; WITH_POSTGRES=0; SKIP_SETUP=0; SKIP_TENSORS=0; REBUILD_STATS=0
RESULTS_DIR=""; TENSOR_DIR="output/tensor_objs"; THREADS=""; JOBS=""; RESUME=0; DRY_RUN=0; STOP_ON_ERROR=0
set_mode() { [ -n "$MODE" ] && [ "$MODE" != "$1" ] && { echo "reproduce.sh: only one mode allowed ($MODE, $1)" >&2; exit 2; }; MODE=$1; }
while [ $# -gt 0 ]; do
  case "$1" in
    --figures-only) set_mode figures-only ;;
    --quick) set_mode quick ;;
    --core) set_mode core ;;
    --full) set_mode full ;;
    --setup-only) set_mode setup-only ;;
    --with-sketches) WITH_SKETCHES=1 ;;
    --with-postgres) WITH_POSTGRES=1 ;;
    --skip-setup) SKIP_SETUP=1 ;;
    --skip-tensors) SKIP_TENSORS=1 ;;
    --rebuild-statistics) REBUILD_STATS=1 ;;
    --results-dir) RESULTS_DIR="${2:?--results-dir needs a value}"; shift ;;
    --results-dir=*) RESULTS_DIR="${1#*=}" ;;
    --tensor-dir) TENSOR_DIR="${2:?--tensor-dir needs a value}"; shift ;;
    --tensor-dir=*) TENSOR_DIR="${1#*=}" ;;
    --threads|--jobs)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "reproduce.sh: $1 needs a positive integer" >&2; exit 2; }
      if [ "$1" = --threads ]; then THREADS=$2; else JOBS=$2; fi; shift ;;
    --resume) RESUME=1 ;;
    --keep-going) STOP_ON_ERROR=0 ;;
    --stop-on-error) STOP_ON_ERROR=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "reproduce.sh: unknown argument '$1' (see --help)" >&2; exit 2 ;;
  esac
  shift
done
MODE=${MODE:-core}
if [ "$MODE" = full ]; then WITH_SKETCHES=1; WITH_POSTGRES=1; fi
if [ -z "$RESULTS_DIR" ]; then
  if [ "$MODE" = quick ]; then RESULTS_DIR=results/quick; else RESULTS_DIR=results/reproduced; fi
fi

# repo-relative paths (several scripts print paths relative to the repo root)
relpath() {  # $1 = path (absolute or relative to the repo root) -> repo-relative path, or fail
  local abs
  abs="$(realpath -m -- "$1")" || return 1
  case "$abs" in
    "$REPO_ROOT") echo "." ;;
    "$REPO_ROOT"/*) echo "${abs#"$REPO_ROOT"/}" ;;
    *) return 1 ;;
  esac
}
RESULTS_DIR="$(relpath "$RESULTS_DIR")" || { echo "reproduce.sh: --results-dir must be inside $REPO_ROOT" >&2; exit 2; }
TENSOR_DIR="$(relpath "$TENSOR_DIR")" || { echo "reproduce.sh: --tensor-dir must be inside $REPO_ROOT" >&2; exit 2; }
case "$RESULTS_DIR" in
  results/paper|results/paper/*|.) echo "reproduce.sh: --results-dir must not be results/paper or the repo root" >&2; exit 2 ;;
  results/authors_run_*)
    echo "reproduce.sh: $RESULTS_DIR is the authors' snapshot (tracked in git) and is read-only. To diff a run against it:" \
         "scripts/compare_with_paper.py --results-dir <your results> --paper-dir $RESULTS_DIR (README Section 3)." >&2
    exit 2 ;;
esac
# figures/tables of results/reproduced go to figures/ and tables/ (docs); any other results dir X to
# figures/<basename X>/ and tables/<basename X>/, so a --quick run never overwrites the full figures.
if [ "$RESULTS_DIR" = results/reproduced ]; then FIG_DIR=figures; TAB_DIR=tables
else FIG_DIR="figures/$(basename "$RESULTS_DIR")"; TAB_DIR="tables/$(basename "$RESULTS_DIR")"; fi

NPROC="$(nproc 2>/dev/null || echo 4)"
# compile jobs: at most 8, and ~0.5 GB of available RAM per job (a HiGHS compile job peaks at ~0.4 GB; with
# nproc jobs the C++ build, not the experiments, sets the memory peak of --quick on a many-core machine)
default_jobs() {
  local j=$NPROC m
  [ "$j" -gt 8 ] && j=8
  m=$(awk '/^MemAvailable:/ {print int($2 / 524288)}' /proc/meminfo 2>/dev/null)
  if [ -n "$m" ] && [ "$m" -lt "$j" ]; then j=$m; fi
  [ "$j" -lt 1 ] && j=1
  echo "$j"
}
JOBS=${JOBS:-$(default_jobs)}
LP_THREADS=${THREADS:-$(( NPROC / 2 < 1 ? 1 : (NPROC / 2 > 24 ? 24 : NPROC / 2) ))}
# optimized path: 8 threads as in the README's measurement (fewer on small machines)
OPT_THREADS=${THREADS:-$(( NPROC / 2 < 1 ? 1 : (NPROC / 2 > 8 ? 8 : NPROC / 2) ))}

# Python: the project venv (scripts/setup_env.sh); Docker builds the same venv at /workspace/.venv.
# PYTHON, if set, must be an interpreter WITH the requirements installed. A bare Python 3.11 (what
# scripts/setup_env.sh needs on a distribution without python3.11) is passed on as BASE_PYTHON instead:
# setup_env builds .venv with it and the steps use .venv/bin/python.
PYTHON_NOTE=""
if [ -n "${PYTHON:-}" ] && ! "$PYTHON" -c 'import duckdb, ortools' >/dev/null 2>&1; then
  if "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' >/dev/null 2>&1; then
    export BASE_PYTHON="$PYTHON"
    PYTHON_NOTE="PYTHON=$PYTHON has no requirements installed: used as BASE_PYTHON to create .venv (scripts/setup_env.sh); the steps run with .venv/bin/python"
    unset PYTHON
  else
    PYTHON_NOTE="PYTHON=$PYTHON cannot import duckdb/ortools and is not Python 3.11: the steps will fail. Unset PYTHON (the default is .venv/bin/python), or set BASE_PYTHON=/path/to/python3.11 for scripts/setup_env.sh"
  fi
fi
PY="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
IN_DOCKER=${CORRBOUND_DOCKER:-0}

# Controlled environment: the experiment scripts set CORRBOUND_MODE / BENCHMARK / thread variables
# themselves (mostly with setdefault), so values leaking in from the caller's shell must not win.
unset CORRBOUND_MODE BENCHMARK OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS 2>/dev/null || true
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}   # deterministic set order (last-bit stable LP construction)
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/reproduce_${MODE}_${TS}.log"
STATE_DIR="logs/reproduce_state/$(echo "$RESULTS_DIR" | tr '/' '_')"

# ------------------------------------------------------------------------------------------------ helpers
now() { date +%s.%N; }
ts() { date '+%Y-%m-%d %H:%M:%S'; }
say() { echo "[$(ts)] $*"; }
fmt_s() { awk -v s="$1" 'BEGIN { if (s < 10) printf "%.1f s", s; else if (s < 90) printf "%.0f s", s; else if (s < 5400) printf "%.1f min", s/60; else printf "%.2f h", s/3600 }'; }

db_has_statistics() {  # $1 bench -> 0 if data/duckdb/<bench>_duckdb.db has the norms table
  local db="data/duckdb/${1}_duckdb.db"
  [ -f "$db" ] && [ -x "$PY" ] || return 1
  "$PY" - "$db" <<'PY'
import sys
import duckdb
try:
    con = duckdb.connect(sys.argv[1], read_only=True)
except Exception as e:  # locked by another process: assume it is a complete, used DB
    print(f"[reproduce] cannot open {sys.argv[1]} read-only ({e}); assuming its statistics exist")
    sys.exit(0)
n = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'norms'").fetchone()[0]
sys.exit(0 if n else 1)
PY
}

setup_data() {  # $1 = "stats joblight" ; IMDB cache handling for Docker, then scripts/setup_data.sh
  local imdb=data/datasets/imdb
  if [[ " $1 " == *" joblight "* ]] && [ -n "${CORRBOUND_IMDB_CACHE:-}" ] && [ -z "${CORRBOUND_IMDB_DIR:-}" ]; then
    # Docker: the IMDB CSVs live in (or are downloaded into) the volume $CORRBOUND_IMDB_CACHE
    mkdir -p "$CORRBOUND_IMDB_CACHE"
    if [ -L "$imdb" ] || [ ! -e "$imdb" ]; then
      ln -sfn "$CORRBOUND_IMDB_CACHE" "$imdb"
      echo "[reproduce] $imdb -> $CORRBOUND_IMDB_CACHE"
    fi
  fi
  scripts/setup_data.sh --benchmarks "$1" || return
  if [ "$IN_DOCKER" = 1 ] && [ -n "${CORRBOUND_IMDB_CACHE:-}" ] && [ -d "$CORRBOUND_IMDB_CACHE" ]; then
    if [ -z "${CORRBOUND_IMDB_BIND:-}" ] && [ -e "$CORRBOUND_IMDB_CACHE/.downloaded_by_setup_data" ]; then
      # CSVs that setup_data.sh downloaded into our named volume: the postgres service (uid 999) reads them
      chmod -R a+rX "$CORRBOUND_IMDB_CACHE" 2>/dev/null || true
    elif [ -n "$(find "$CORRBOUND_IMDB_CACHE" -maxdepth 1 -name '*.csv' ! -perm -o+r -print -quit 2>/dev/null)" ]; then
      # someone else's CSVs (CORRBOUND_IMDB_DIR, or a host directory mounted with plain 'docker run -v'):
      # never change their permissions, only warn
      echo "[reproduce] note: some IMDB CSVs in /data/imdb are not world-readable; the postgres service" \
           "(--full) needs them: run 'chmod -R a+rX ${CORRBOUND_IMDB_BIND:-<the host directory>}' on the host"
    fi
  fi
}

check_pickles() {  # $1 dir, $2 bench, $3.. ranks : the pickles --skip-tensors relies on
  local dir=$1 b=$2 missing=0 f; shift 2
  for f in "dict_vectors_two_way_join_${b}.pkl" $(for r in "$@"; do echo "dict_vectors_k_way_join_${b}_${r}.pkl"; done); do
    if [ -s "$dir/$f" ]; then echo "  ok      $dir/$f"; else echo "  MISSING $dir/$f"; missing=1; fi
  done
  [ "$missing" = 0 ] || echo "[reproduce] --skip-tensors: pickles missing; run without --skip-tensors (scripts/build_tensors.py)"
  return "$missing"
}

pg_check() {  # reachable PostgreSQL with the IMDB tables (libpq env PGHOST/PGPORT/PGUSER/PGPASSWORD/PGDATABASE)
  PGHOST=${PGHOST:-localhost} PGPORT=${PGPORT:-5432} PGDATABASE=${PGDATABASE:-imdb} "$PY" - <<'PY'
import os, sys
import psycopg2
where = f"{os.environ['PGHOST']}:{os.environ['PGPORT']}/{os.environ['PGDATABASE']}"
try:
    con = psycopg2.connect(connect_timeout=15)
    cur = con.cursor()
    cur.execute("SELECT version()")
    print(f"[pg_check] {where}: {cur.fetchone()[0]}")
    cur.execute("SELECT count(*) FROM title")
    print(f"[pg_check] title has {cur.fetchone()[0]} rows")
    cur.execute("LOAD 'pg_hint_plan'")
    print("[pg_check] pg_hint_plan loads")
except Exception as e:
    print(f"[pg_check] PostgreSQL not usable at {where}: {e}".rstrip())
    print("[pg_check] start it (docs/POSTGRES.md, docs/DOCKER.md) or drop --with-postgres")
    sys.exit(1)
PY
}

# ------------------------------------------------------------------------------------------------ plan
S_NAME=(); S_EST=(); S_DEPS=(); S_CMD=(); S_SHOW=()
add() {  # add NAME EST_SECONDS "DEPS" CMD ARGS...
  local name=$1 est=$2 deps=$3; shift 3
  S_NAME+=("$name"); S_EST+=("$est"); S_DEPS+=("$deps"); S_CMD+=("$(printf '%q ' "$@")"); S_SHOW+=("")
}
shown_as() { S_SHOW[${#S_SHOW[@]} - 1]="$*"; }   # printable form of the last step (internal shell functions)
NOTES=()
note() { NOTES+=("$*"); }
[ -n "$PYTHON_NOTE" ] && note "$PYTHON_NOTE"

declare -A INPLACE=()
RANKS_stats="5000 10000 15000 20000 25000 30000 9000000"
RANKS_joblight="50000 100000 250000 500000 750000 1000000 9000000"
DEFAULT_TENSOR_DIR=output/tensor_objs

setup_env_est() {  # seconds: an existing venv or uv ~40 s; a new venv with pip 1-4 min (3.2 min measured on NFS)
  if [ -x "$REPO_ROOT/.venv/bin/python" ] || command -v uv >/dev/null 2>&1; then echo 40; else echo 180; fi
}

plan_setup() {  # $1 = benchmarks
  if [ "$SKIP_SETUP" = 1 ]; then
    note "--skip-setup: setup_env, setup_data, build_cpp and the native build are not run"
    local miss=()
    [ -x "$PY" ] || miss+=("$PY (scripts/setup_env.sh)")
    [ -x src/corrbound/cpp_solver/corrbound_parallel/build/corrbound_parallel ] || miss+=("the C++ LP runner (scripts/build_cpp.sh)")
    compgen -G 'src/corrbound/LpFlow/flow_bound_wrapper*.so' >/dev/null || miss+=("LpFlow (scripts/build_cpp.sh)")
    if [ ${#miss[@]} -gt 0 ]; then
      local m; m="$(printf '%s; ' "${miss[@]}")"
      note "--skip-setup, but missing: ${m%; }. The steps that need them will fail: build them first or drop --skip-setup"
    fi
    return
  fi
  if [ "$IN_DOCKER" = 1 ]; then note "Docker: Python deps are baked into the image (setup_env skipped)"
  elif [ -n "${PYTHON:-}" ]; then note "PYTHON=$PYTHON is set: setup_env skipped (it only manages $REPO_ROOT/.venv)"
  else add setup_env "$(setup_env_est)" "" scripts/setup_env.sh; fi
  local est=5; [[ " $1 " == *" joblight "* ]] && est=170   # + IMDB download (1.2 GB) on a fresh machine
  add setup_data "$est" "setup_env" setup_data "$1"
  shown_as "scripts/setup_data.sh --benchmarks \"$1\"$([ "$IN_DOCKER" = 1 ] && echo "   (Docker: after linking data/datasets/imdb -> \$CORRBOUND_IMDB_CACHE)")"
  add build_cpp 135 "" env JOBS="$JOBS" scripts/build_cpp.sh
  add build_native 5 "" bash src/corrbound/native/build.sh
  if [ "$WITH_SKETCHES" = 1 ]; then add setup_sketches 180 "setup_env" env MAX_JOBS="$JOBS" scripts/setup_sketches.sh; fi
}

plan_pg_check() {  # right after the setup steps: a PG* setting that does not connect shows up before hours of experiments
  [ "$WITH_POSTGRES" = 1 ] || return 0
  add postgres_check 2 "setup_env" pg_check
  shown_as "(internal check: python + psycopg2 connect to \$PGHOST:\$PGPORT/\$PGDATABASE, SELECT count(*) FROM title, LOAD 'pg_hint_plan')"
  if [ -z "${PGHOST:-}${PGPORT:-}${PGDATABASE:-}" ]; then
    note "--with-postgres: PGHOST/PGPORT/PGDATABASE are not set, so localhost:5432/imdb is used; the Docker service is at PGHOST=localhost PGPORT=5433 PGDATABASE=imdblight from the host (docs/POSTGRES.md)"
  fi
}

sdep() {  # $1 bench -> the step the statistics tables of <bench> come from (for dependencies)
  if [ "${INPLACE[$1]:-0}" = 1 ]; then echo "statistics_$1"; else echo setup_data; fi
}

plan_statistics() {  # $1 bench
  local b=$1 args=() est
  if [ "$REBUILD_STATS" = 1 ] || ! db_has_statistics "$b" >/dev/null 2>&1; then
    INPLACE[$b]=1; args=(--in-place)
    note "statistics_$b: built IN data/duckdb/${b}_duckdb.db (missing or --rebuild-statistics): tensors, blobs and LP exports are rebuilt afterwards"
  fi
  if [ "$b" = stats ]; then est=110; else est=100; fi
  add "statistics_$b" "$est" "setup_data" "$PY" scripts/build_statistics.py --benchmark "$b" --results-dir "$RESULTS_DIR" "${args[@]}"
}

plan_tensors() {  # $1 bench, $2 quick(0/1)
  local b=$1 q=$2 ranks est dep
  dep=$(sdep "$b")
  if [ "$q" = 1 ]; then ranks=$([ "$b" = stats ] && echo 15000 || echo 250000)
  elif [ "$b" = stats ]; then ranks=$RANKS_stats; else ranks=$RANKS_joblight; fi
  if [ "$SKIP_TENSORS" = 1 ]; then
    if [ "${INPLACE[$b]:-0}" = 1 ]; then
      echo "reproduce.sh: --skip-tensors is not possible: the $b statistics are (re)built in the DB, which changes" \
           "the MCV/histogram ids the pickles are addressed by. Drop --skip-tensors." >&2
      exit 2
    fi
    # shellcheck disable=SC2086
    add "tensors_$b" 0 "" check_pickles "$TENSOR_DIR" "$b" $ranks
    shown_as "(internal check: the pickles $TENSOR_DIR/dict_vectors_{two_way_join_${b},k_way_join_${b}_<R>}.pkl exist, R in: $ranks)"
    return
  fi
  if [ "$b" = stats ]; then est=$([ "$q" = 1 ] && echo 100 || echo 125); else est=$([ "$q" = 1 ] && echo 450 || echo 500); fi
  local qa=(); [ "$q" = 1 ] && qa=(--quick)
  add "tensors_$b" "$est" "$dep" "$PY" scripts/build_tensors.py --benchmark "$b" "${qa[@]}" \
      --out-dir "$TENSOR_DIR" --results-dir "$RESULTS_DIR"
}

plan_figures() {  # figures + tables of RESULTS_DIR (and of the paper unless quick)
  local with_paper=$1
  if [ "$with_paper" = 1 ]; then
    add figures_paper 10 "" "$PY" scripts/make_figures.py --source paper
    add tables_paper 1 "" "$PY" scripts/make_tables.py --source paper
  fi
  add table_optimized 1 "" "$PY" scripts/make_table_optimized.py --results-dir "$RESULTS_DIR" \
      --out "$TAB_DIR/table_optimized_vs_paper.tex"
  add figures_reproduced 10 "" "$PY" scripts/make_figures.py --source reproduced --results-dir "$RESULTS_DIR" --out "$FIG_DIR"
  add tables_reproduced 1 "" "$PY" scripts/make_tables.py --source reproduced --results-dir "$RESULTS_DIR" --out "$TAB_DIR"
  add compare_with_paper 2 "" "$PY" scripts/compare_with_paper.py --results-dir "$RESULTS_DIR"
}

has_results() { [ -d "$1" ] && [ -n "$(find "$1" -type f \( -name '*.csv' -o -name '*.json' \) -print -quit 2>/dev/null)" ]; }

plan_figures_only() {
  local dep=""
  # needs only the Python venv: create it on a fresh clone (the other setup steps are not needed)
  if [ ! -x "$PY" ] && [ "$SKIP_SETUP" = 0 ] && [ "$IN_DOCKER" != 1 ] && [ -z "${PYTHON:-}" ]; then
    add setup_env "$(setup_env_est)" "" scripts/setup_env.sh
    dep=setup_env
    note "no $PY yet: scripts/setup_env.sh runs first (~40 s with uv, 1-4 min with pip)"
  fi
  add figures_paper 10 "$dep" "$PY" scripts/make_figures.py --source paper
  add tables_paper 1 "$dep" "$PY" scripts/make_tables.py --source paper
  OUT_SUMMARY="figures figures/paper/   tables tables/paper/   (from results/paper/)"
  if has_results "$RESULTS_DIR"; then
    OUT_SUMMARY+="; from $RESULTS_DIR/: figures $FIG_DIR/   tables $TAB_DIR/   $RESULTS_DIR/COMPARISON.md"
    note "$RESULTS_DIR holds results: its figures/tables are regenerated too ($FIG_DIR/, $TAB_DIR/)"
    if [ -n "$(find "$RESULTS_DIR/estimation_time_optimized" -name 'summary*.json' -print -quit 2>/dev/null)" ]; then
      add table_optimized 1 "$dep" "$PY" scripts/make_table_optimized.py --results-dir "$RESULTS_DIR" \
          --out "$TAB_DIR/table_optimized_vs_paper.tex"
    fi
    add figures_reproduced 10 "$dep" "$PY" scripts/make_figures.py --source reproduced --results-dir "$RESULTS_DIR" --out "$FIG_DIR"
    add tables_reproduced 1 "$dep" "$PY" scripts/make_tables.py --source reproduced --results-dir "$RESULTS_DIR" --out "$TAB_DIR"
    add compare_with_paper 2 "$dep" "$PY" scripts/compare_with_paper.py --results-dir "$RESULTS_DIR"
  else
    note "no results in $RESULTS_DIR: only the paper figures/tables are built"
  fi
}

plan_quick() {
  local RD=$RESULTS_DIR B=stats
  plan_setup "stats"
  plan_pg_check
  plan_statistics stats
  plan_tensors stats 1
  add accuracy_stats 10 "tensors_stats" env OPENBLAS_NUM_THREADS=1 "$PY" -m benchmarks.experiments.accuracy_acyclic_tensor \
      --benchmark stats --R d --lpbound --quick --results-dir "$RD" --tensor-dir "$TENSOR_DIR"
  # --recompute-stats: time the SM precompute in every run, so that Table 2's "measured by this run" SM cells are
  # never left over from an earlier --quick run into the same results/quick
  add cyclic_corrbound_e 50 "setup_data build_cpp" "$PY" scripts/run_cyclic.py --mode corrbound_e --quick 10 \
      --precompute-repeats 1 --recompute-stats --results-dir "$RD"
  add cyclic_lpbound 5 "cyclic_corrbound_e" "$PY" scripts/run_cyclic.py --mode lpbound --quick 10 --results-dir "$RD"
  add sketch_prefiltered 25 "$(sdep stats)" "$PY" scripts/run_sketches.py --prefiltered --bins 10000 --results-dir "$RD"
  if [ "$WITH_SKETCHES" = 1 ]; then
    add sketches 130 "setup_sketches $(sdep stats)" "$PY" scripts/run_sketches.py --benchmark stats --quick --results-dir "$RD"
  fi
  add native_blobs_stats 5 "tensors_stats build_native" "$PY" -m corrbound.native.export_blobs --benchmark stats \
      --tensor-dir "$TENSOR_DIR" --verify
  if [ "$TENSOR_DIR" = "$DEFAULT_TENSOR_DIR" ]; then
    add native_parity_stats 15 "native_blobs_stats" "$PY" -m corrbound.native.parity_check --benchmark stats \
        --queries 1-10 --out-dir "$RD/estimation_time_optimized/stats"
  else
    note "native_parity skipped: parity_check reads the pickles from $DEFAULT_TENSOR_DIR only (--tensor-dir $TENSOR_DIR)"
  fi
  local v
  for v in lpbound corrbound_d; do
    add "lp_export_${B}_$v" 5 "$([ $v = lpbound ] && sdep stats || echo tensors_stats)" \
        "$PY" scripts/export_lps.py --benchmark "$B" --variant "$v" --quick --tensor-dir "$TENSOR_DIR"
    add "lp_timing_${B}_$v" 3 "lp_export_${B}_$v build_cpp accuracy_stats" "$PY" scripts/run_lp_timing.py \
        --benchmark "$B" --variant "$v" --quick --threads "$LP_THREADS" --results-dir "$RD"
  done
  add table1_lines 3 "lp_timing_stats_corrbound_d" "$PY" scripts/run_estimation_paper.py --print-only \
      --benchmark stats --estimators lpbound,corrbound_d --results-dir "$RD"
  add optimized_stats 5 "native_blobs_stats lp_export_stats_corrbound_d" "$PY" scripts/run_estimation_optimized.py \
      --benchmark stats --queries 1-3 --threads "$OPT_THREADS" --results-dir "$RD" --tensor-dir "$TENSOR_DIR" \
      --lp-json-dir output/lp_json/stats/corrbound_d_R15000_quick
  if [ "$WITH_POSTGRES" = 1 ]; then
    # --quick builds no JOBlight tensors, so the smoke test times TrueCard, LpBound and Postgres only
    add postgres_eval 40 "postgres_check" "$PY" scripts/run_postgres_evaluation.py --quick \
        --methods truecardinality,lpbound,postgres --results-dir "$RD"
  fi
  plan_figures 0
}

plan_core() {
  local RD=$RESULTS_DIR b v
  plan_setup "stats joblight"
  plan_pg_check
  for b in stats joblight; do plan_statistics "$b"; done
  for b in stats joblight; do plan_tensors "$b" 0; done
  # accuracy (Fig 1, Fig 4, Table 1 GIP) + JOBlight subquery estimates (injected in the Postgres run of Fig 5).
  # The STATS subquery estimates feed no figure or table and are not run (README Section 7).
  add accuracy_stats 220 "tensors_stats" env OPENBLAS_NUM_THREADS=1 "$PY" -m benchmarks.experiments.accuracy_acyclic_tensor \
      --benchmark stats --R all --lpbound --results-dir "$RD" --tensor-dir "$TENSOR_DIR"
  add accuracy_joblight 210 "tensors_joblight" env OPENBLAS_NUM_THREADS=1 "$PY" -m benchmarks.experiments.accuracy_acyclic_tensor \
      --benchmark joblight --R all --lpbound --results-dir "$RD" --tensor-dir "$TENSOR_DIR"
  add accuracy_subq_joblight 160 "tensors_joblight" env OPENBLAS_NUM_THREADS=1 "$PY" -m benchmarks.experiments.accuracy_acyclic_tensor \
      --benchmark joblight --subqueries --R d --lpbound --results-dir "$RD" --tensor-dir "$TENSOR_DIR"
  # Fig 2 + Table 2 SM column
  add cyclic_corrbound_e 625 "setup_data build_cpp" "$PY" scripts/run_cyclic.py --mode corrbound_e --recompute-stats --results-dir "$RD"
  add cyclic_lpbound 105 "cyclic_corrbound_e" "$PY" scripts/run_cyclic.py --mode lpbound --results-dir "$RD"
  # Fig 3 (pre-filtered CorrBound-s: uses the shipped UCISketch sub-query estimates, no torch needed)
  add sketch_prefiltered 110 "$(sdep stats)" "$PY" scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000 \
      --results-dir "$RD"
  # CorrBound-s (Fig 1 sketch boxes, Table 1/2 rows): torch + kwisehash
  if [ "$WITH_SKETCHES" = 1 ]; then
    add sketches 300 "setup_sketches $(sdep stats) $(sdep joblight)" "$PY" scripts/run_sketches.py --results-dir "$RD"
  fi
  # native blobs from the (new) pickles + parity against the Python path
  for b in stats joblight; do
    add "native_blobs_$b" 5 "tensors_$b build_native" "$PY" -m corrbound.native.export_blobs --benchmark "$b" \
        --tensor-dir "$TENSOR_DIR" --verify
    if [ "$TENSOR_DIR" = "$DEFAULT_TENSOR_DIR" ]; then
      add "native_parity_$b" "$([ "$b" = stats ] && echo 20 || echo 10)" "native_blobs_$b" "$PY" -m corrbound.native.parity_check \
          --benchmark "$b" --out-dir "$RD/estimation_time_optimized/$b"
    fi
  done
  [ "$TENSOR_DIR" = "$DEFAULT_TENSOR_DIR" ] || note "native_parity skipped: parity_check reads pickles from $DEFAULT_TENSOR_DIR only"
  # Table 1 LP part: export the Berge LPs of all subqueries, time them with the C++ HiGHS runner
  for b in stats joblight; do
    for v in lpbound corrbound_d corrbound_e; do
      local est
      if [ "$b" = stats ]; then est=600; else est=$([ $v = corrbound_e ] && echo 200 || echo 160); fi
      add "lp_export_${b}_$v" "$est" "$([ $v = lpbound ] && sdep "$b" || echo "tensors_$b")" \
          "$PY" scripts/export_lps.py --benchmark "$b" --variant "$v" --tensor-dir "$TENSOR_DIR"
      add "lp_timing_${b}_$v" "$([ "$b" = stats ] && echo 60 || echo 20)" "lp_export_${b}_$v build_cpp accuracy_$b" \
          "$PY" scripts/run_lp_timing.py --benchmark "$b" --variant "$v" --threads "$LP_THREADS" --results-dir "$RD"
    done
  done
  # CorrBound-s LPs (Table 1 "+ LP" of CorrBound-s): its own LPs, from the seed-0 sketches of the sketches step
  # (no join-corr-norm rows, only 2-/3-way sketch rows; without them the table shows CorrBound-d's LP time, marked)
  if [ "$WITH_SKETCHES" = 1 ]; then
    for b in stats joblight; do
      add "lp_export_${b}_corrbound_s" "$([ "$b" = stats ] && echo 600 || echo 120)" "sketches" \
          "$PY" scripts/export_lps.py --benchmark "$b" --variant corrbound_s --results-dir "$RD"
      add "lp_timing_${b}_corrbound_s" "$([ "$b" = stats ] && echo 60 || echo 20)" "lp_export_${b}_corrbound_s build_cpp" \
          "$PY" scripts/run_lp_timing.py --benchmark "$b" --variant corrbound_s --threads "$LP_THREADS" --results-dir "$RD"
    done
  fi
  add table1_lines 3 "" "$PY" scripts/run_estimation_paper.py --print-only --benchmark stats joblight --results-dir "$RD"
  # optimized (native) path (table_optimized_vs_paper.tex: vs. the paper's Table 1)
  for b in joblight stats; do
    add "optimized_$b" "$([ "$b" = stats ] && echo 70 || echo 20)" "native_blobs_$b lp_export_${b}_corrbound_d" \
        "$PY" scripts/run_estimation_optimized.py --benchmark "$b" --threads "$OPT_THREADS" --results-dir "$RD" \
        --tensor-dir "$TENSOR_DIR"
  done
  # Fig 5 / Table 3 (PostgreSQL with pg_hint_plan)
  if [ "$WITH_POSTGRES" = 1 ]; then
    add postgres_eval 6900 "postgres_check accuracy_subq_joblight" "$PY" scripts/run_postgres_evaluation.py --num-runs 3 \
        --tensor-dir "$TENSOR_DIR" --results-dir "$RD"
  fi
  plan_figures 1
}

OUT_SUMMARY="results $RESULTS_DIR/   figures $FIG_DIR/   tables $TAB_DIR/"
[ "$MODE" = core ] || [ "$MODE" = full ] && OUT_SUMMARY+="   (+ figures/paper/, tables/paper/)"
[ "$MODE" = setup-only ] && OUT_SUMMARY="(setup only: .venv, data/, third_party/HiGHS, native library)"
case "$MODE" in
  figures-only) plan_figures_only ;;
  quick) plan_quick ;;
  core|full) plan_core ;;
  setup-only)
    if [ "$SKIP_SETUP" = 1 ]; then echo "reproduce.sh: --setup-only with --skip-setup does nothing" >&2; exit 2; fi
    plan_setup "stats joblight" ;;
esac
if [ "$MODE" = figures-only ] && [ $((WITH_SKETCHES + WITH_POSTGRES + SKIP_TENSORS + REBUILD_STATS)) -gt 0 ]; then
  note "--figures-only ignores --with-*, --skip-tensors and --rebuild-statistics"
fi

EST_TOTAL=0
for e in "${S_EST[@]}"; do EST_TOTAL=$((EST_TOTAL + e)); done
if [ ! -x "$PY" ] && [[ " ${S_NAME[*]} " != *" setup_env "* ]]; then
  if [ "$DRY_RUN" = 1 ]; then note "WARNING: $PY does not exist: run scripts/setup_env.sh first"
  else
    echo "reproduce.sh: $PY not found. Run scripts/setup_env.sh first$([ "$SKIP_SETUP" = 1 ] && echo ' (or drop --skip-setup)')." >&2
    exit 2
  fi
fi

step_cmd() {  # $1 step index -> printable command of that step
  if [ -n "${S_SHOW[$1]}" ]; then echo "${S_SHOW[$1]}"; else show_cmd "${S_CMD[$1]}"; fi
}

show_cmd() {  # printable form of a stored (printf %q) command
  local c=${1//\\,/,}
  c=${c//\\ / }
  echo "${c//"$REPO_ROOT"\//}"
}

declare -A RERUN=()   # steps that run (again) in this invocation: their dependants must run too

marker_valid() {  # $1 step index: done in an earlier run and no upstream marker is newer
  local i=$1 m d name=${S_NAME[$1]}
  case "$name" in
    # figures/tables/summaries read everything before them: always rerun (seconds). The setup and build
    # steps are idempotent (seconds when done) and part of their output may not persist (Docker: the
    # container's venv and symlinks are gone after `docker compose run --rm`), so they always run as well.
    figures_*|tables_*|table_*|table1_lines|compare_with_paper|setup_*|build_*|postgres_check) return 1 ;;
    # the statistics are (re)built IN the DB this time (e.g. setup_data just rebuilt a DB without them, as
    # after `docker compose down -v`): an earlier marker says nothing about this DB
    statistics_*) [ "${INPLACE[${name#statistics_}]:-0}" = 1 ] && return 1 ;;
  esac
  m="$STATE_DIR/$name.ok"
  [ -f "$m" ] || return 1
  for d in ${S_DEPS[$i]}; do
    case "$d" in setup_*|build_*) continue ;; esac   # re-running an idempotent setup/build step changes nothing downstream
    [ -n "${RERUN[$d]:-}" ] && return 1
    [ -f "$STATE_DIR/$d.ok" ] && [ "$STATE_DIR/$d.ok" -nt "$m" ] && return 1
  done
  return 0
}

print_header() {
  echo "================================================================================================"
  echo " CorrBound reproduce.sh --$MODE   ($(ts))"
  echo "   repo        $REPO_ROOT  (git $(git rev-parse --short HEAD 2>/dev/null || echo "${CORRBOUND_GIT_COMMIT:-?}")$([ -n "$(git status --porcelain 2>/dev/null | head -1)" ] && echo ', uncommitted changes'))"
  echo "   outputs     $OUT_SUMMARY$([ "$MODE" = figures-only ] || [ "$MODE" = setup-only ] || echo "   tensors $TENSOR_DIR")"
  echo "   python      $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || echo 'not found yet'))"
  echo "   machine     $(uname -m), $NPROC hw threads, $(awk '/MemTotal/ {printf "%.0f GiB RAM", $2/1048576}' /proc/meminfo 2>/dev/null), load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)$([ "$IN_DOCKER" = 1 ] && echo ', Docker')"
  echo "   options     sketches=$WITH_SKETCHES postgres=$WITH_POSTGRES skip-setup=$SKIP_SETUP skip-tensors=$SKIP_TENSORS rebuild-statistics=$REBUILD_STATS resume=$RESUME threads(LP)=$LP_THREADS threads(native)=$OPT_THREADS jobs=$JOBS"
  echo "   estimate    $(fmt_s "$EST_TOTAL") for ${#S_NAME[@]} steps (measured on a shared 2x Xeon Silver 4214; see docs/RUNTIME_ESTIMATES.md)"
  local n; for n in "${NOTES[@]}"; do echo "   note        $n"; done
  echo "================================================================================================"
}

# ------------------------------------------------------------------------------------------------ dry run
if [ "$DRY_RUN" = 1 ]; then
  print_header
  for i in "${!S_NAME[@]}"; do
    r=""
    if [ "$RESUME" = 1 ]; then
      if marker_valid "$i"; then r="  [resume: would be skipped]"; else RERUN[${S_NAME[$i]}]=1; fi
    fi
    printf '%2d  %-28s ~%-9s deps: %s%s\n      %s\n' "$((i + 1))" "${S_NAME[$i]}" "$(fmt_s "${S_EST[$i]}")" \
      "${S_DEPS[$i]:--}" "$r" "$(step_cmd "$i")"
  done
  exit 0
fi

# ------------------------------------------------------------------------------------------------ run
mkdir -p logs "$STATE_DIR"
exec 3>&1 4>&2
# tee ignores Ctrl-C (SIGINT goes to the whole process group), so the summary still reaches log and terminal
exec > >(trap '' INT TERM; exec tee -a "$LOG") 2>&1
TEE_PID=$!
declare -A ST=() SECS=()
CUR=""; T_START=$(now)

summary() {
  local rc=$? i name nok=0 nfail=0 nskip=0 nres=0 est_ran=0 tsv="${LOG%.log}.summary.tsv"
  [ -n "$CUR" ] && { ST[$CUR]="INTERRUPTED"; SECS[$CUR]=$(awk -v a="$T_STEP" -v b="$(now)" 'BEGIN{printf "%.1f", b-a}'); }
  echo
  echo "================================ reproduce.sh --$MODE: summary ================================="
  printf '%3s  %-28s %10s %10s  %s\n' "#" "step" "estimate" "measured" "status"
  printf 'step\testimate_s\tmeasured_s\tstatus\n' > "$tsv"
  for i in "${!S_NAME[@]}"; do
    name=${S_NAME[$i]}
    local st=${ST[$name]:-not run} sec=${SECS[$name]:-}
    printf '%3d  %-28s %10s %10s  %s\n' "$((i + 1))" "$name" "$(fmt_s "${S_EST[$i]}")" \
      "$([ -n "$sec" ] && fmt_s "$sec" || echo -)" "$st"
    printf '%s\t%s\t%s\t%s\n' "$name" "${S_EST[$i]}" "${sec:-}" "$st" >> "$tsv"
    case "$st" in
      ok) nok=$((nok + 1)) ;;
      resumed*) nres=$((nres + 1)) ;;
      FAIL*|INTERRUPTED) nfail=$((nfail + 1)) ;;
      *) nskip=$((nskip + 1)) ;;
    esac
    case "$st" in resumed*) ;; *) est_ran=$((est_ran + ${S_EST[$i]%.*})) ;; esac
  done
  local total; total=$(awk -v a="$T_START" -v b="$(now)" 'BEGIN{printf "%.1f", b-a}')
  echo "------------------------------------------------------------------------------------------------"
  if [ "$nres" -gt 0 ]; then
    # resumed = finished OK in an earlier run (--resume); it counts as ok
    echo " total wall time $(fmt_s "$total") (estimate $(fmt_s "$est_ran") for the steps not resumed); $nok ok," \
         "$nres resumed (ok in an earlier run), $nfail failed, $nskip skipped/not run"
  else
    echo " total wall time $(fmt_s "$total") (estimate $(fmt_s "$EST_TOTAL")); $nok ok, $nfail failed, $nskip skipped/not run"
  fi
  [ -n "${CORRBOUND_RUN_WARNING:-}" ] && echo " WARNING: the figures, tables and COMPARISON.md may include files left over from an earlier run (see the WARNING above)"
  echo " outputs $OUT_SUMMARY"
  echo " log $LOG   summary $tsv"
  echo "================================================================================================"
  exec 1>&3 2>&4 3>&- 4>&-
  wait "$TEE_PID" 2>/dev/null
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
  if [ "$nfail" -gt 0 ]; then exit 1; fi
  exit 0
}
trap summary EXIT
trap 'echo; say "interrupted"; exit 130' INT TERM

print_header
for i in "${!S_NAME[@]}"; do
  name=${S_NAME[$i]}
  blocked=""
  for d in ${S_DEPS[$i]}; do
    case "${ST[$d]:-}" in FAIL*|skipped*|INTERRUPTED) blocked=$d; break ;; esac
  done
  if [ -n "$blocked" ]; then
    ST[$name]="skipped (dependency $blocked did not succeed)"
    say "--- [$((i + 1))/${#S_NAME[@]}] $name: skipped, dependency $blocked did not succeed"
    continue
  fi
  if [ "$RESUME" = 1 ] && marker_valid "$i"; then
    ST[$name]="resumed (done $(cut -c6-16 "$STATE_DIR/$name.ok" 2>/dev/null))"
    say "--- [$((i + 1))/${#S_NAME[@]}] $name: done in an earlier run, skipped (--resume)"
    continue
  fi
  RERUN[$name]=1
  case "$name" in
    figures_reproduced|tables_reproduced|table_optimized|compare_with_paper)
      # these read whatever is in the results dir: after a failed producer step that can be an earlier run's file
      bad=""
      for n in "${S_NAME[@]}"; do
        case "${ST[$n]:-}" in FAIL*|skipped*|INTERRUPTED) bad+="${bad:+, }$n" ;; esac
      done
      if [ -n "$bad" ]; then
        w="steps that failed or were skipped in this run ($TS): $bad. Files of $RESULTS_DIR that these steps would have written may be left over from an earlier run and are still shown as reproduced."
        if [ "$w" != "${CORRBOUND_RUN_WARNING:-}" ]; then export CORRBOUND_RUN_WARNING="$w"; say "WARNING: $w"; fi
      fi ;;
  esac
  say ">>> [$((i + 1))/${#S_NAME[@]}] $name (estimate $(fmt_s "${S_EST[$i]}"))"
  echo "    \$ $(step_cmd "$i")"
  CUR=$name; T_STEP=$(now)
  eval "${S_CMD[$i]}"
  rc=$?
  SECS[$name]=$(awk -v a="$T_STEP" -v b="$(now)" 'BEGIN{printf "%.1f", b-a}')
  CUR=""
  if [ "$rc" = 0 ]; then
    ST[$name]=ok
    date '+%Y-%m-%d %H:%M:%S' > "$STATE_DIR/$name.ok"
    say "<<< $name: ok ($(fmt_s "${SECS[$name]}"))"
  else
    ST[$name]="FAIL (exit $rc)"
    rm -f "$STATE_DIR/$name.ok"
    say "<<< $name: FAILED with exit code $rc after $(fmt_s "${SECS[$name]}") (see the output above)"
    if [ "$STOP_ON_ERROR" = 1 ]; then say "stopping (--stop-on-error)"; exit 1; fi
  fi
done
exit 0
}
