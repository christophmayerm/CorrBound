"""PostgreSQL helpers for the end-to-end evaluation experiment (Fig 5, Table 3).

Estimates are injected with pg_hint_plan ``Rows()`` hints, one hint per
connected subquery, e.g. ``/*+ Rows(mc t #1334883) Rows(mc mi t #10628830) */``.

Only ``psycopg2`` is needed. Connection parameters come from the libpq
environment variables PGHOST / PGPORT / PGDATABASE / PGUSER / PGPASSWORD,
unless given explicitly. Defaults when a variable is unset:
host ``localhost``, port ``5432``, database ``imdb``, user = libpq default.

Cache reset: the LpBound experiment code dropped the OS page cache and restarted
PostgreSQL with ``sudo`` before every run. That is not possible without root
(and not inside a normal container), so :func:`reset_cache` is a no-op unless
a shell command is given (``--reset-cache-cmd`` or env
``CORRBOUND_PG_RESET_CACHE_CMD``). The experiment script instead warms the
cache once and interleaves the estimators per query.
"""

from __future__ import annotations

import os
import re
import subprocess
import time

import psycopg2
import psycopg2.errors

DEFAULTS = {"host": "localhost", "port": 5432, "dbname": "imdb"}

# PostgreSQL settings of the paper's server (PostgreSQL 13.14, see the paper, Sec. 7 setup
# and LpBound-SIGMOD25/data/postgresql.conf). shared_buffers / max_worker_processes need a
# server restart and are set in docker/postgres/postgresql.paper.conf; the rest is per session.
PAPER_SESSION_SETTINGS = {
    "work_mem": "2GB",
    "effective_cache_size": "32GB",
    "max_parallel_workers": 6,
    # PG13 default; "parallelism on" in the paper = default per-gather workers
    "max_parallel_workers_per_gather": 2,
}

# Longest row count we pass to pg_hint_plan (it parses the value with strtod; PG clamps
# row estimates internally anyway).
MAX_HINT_ROWS = 8223372036854775800


# ─────────────────────────────────────────────────────────────────────────────
# connection / session
# ─────────────────────────────────────────────────────────────────────────────
def connection_params(host=None, port=None, dbname=None, user=None) -> dict:
    """Resolve connection parameters: explicit arg > PG* env var > default."""
    params = {
        "host": host or os.environ.get("PGHOST") or DEFAULTS["host"],
        "port": int(port or os.environ.get("PGPORT") or DEFAULTS["port"]),
        "dbname": dbname or os.environ.get("PGDATABASE") or DEFAULTS["dbname"],
    }
    user = user or os.environ.get("PGUSER")
    if user:
        params["user"] = user
    return params


def connect(host=None, port=None, dbname=None, user=None):
    """Autocommit connection with pg_hint_plan loaded (PGPASSWORD is read by libpq)."""
    conn = psycopg2.connect(**connection_params(host, port, dbname, user))
    conn.autocommit = True
    load_pg_hint_plan(conn)
    return conn


class ConnectionLost(RuntimeError):
    """The server could not be reached again after a lost connection."""


def reconnect(host=None, port=None, dbname=None, user=None, wait_s: float = 10, max_wait_s: float = 300):
    """:func:`connect`, retried every ``wait_s`` seconds for up to ``max_wait_s`` seconds (the
    server may be restarting or recovering after a crash). Raises :class:`ConnectionLost`."""
    t0 = time.monotonic()
    while True:
        try:
            return connect(host, port, dbname, user)
        except psycopg2.OperationalError as e:
            if time.monotonic() - t0 + wait_s > max_wait_s:
                raise ConnectionLost(f"could not reconnect to PostgreSQL within {max_wait_s:.0f} s: "
                                     f"{error_info(e)['error']}") from e
            print(f"[pg] reconnect failed ({error_info(e)['error']}); retrying in {wait_s:.0f} s", flush=True)
            time.sleep(wait_s)


def load_pg_hint_plan(conn) -> None:
    """``LOAD 'pg_hint_plan'``. Harmless if it is already in session/shared_preload_libraries;
    non-superusers may not LOAD it, which is fine when it is preloaded."""
    cur = conn.cursor()
    try:
        cur.execute("LOAD 'pg_hint_plan'")
    except psycopg2.Error:
        pass
    finally:
        cur.close()


def _set(cur, name, value) -> bool:
    try:
        if isinstance(value, str):
            cur.execute(f"SET {name} = %s", (value,))
        else:
            cur.execute(f"SET {name} = {value}")
        return True
    except psycopg2.Error:  # unknown GUC on this server version (e.g. enable_memoize on PG13)
        return False


def apply_session_settings(
    conn,
    parallel: bool = True,
    workers_per_gather: int = 2,
    work_mem: str = "2GB",
    effective_cache_size: str = "32GB",
    max_parallel_workers: int = 6,
    jit: str = "off",
    memoize: bool = False,
    statement_timeout_s: float | None = 600,
) -> dict:
    """Per-session settings replicating the paper's server where possible.

    parallel=False -> max_parallel_workers_per_gather = 0 (Table 3 "Paral. off").
    jit: 'on' | 'off' | 'server' (leave the server setting).
    memoize=False disables Memoize (PG14+), which PostgreSQL 13 does not have.
    Returns the effective values (SHOW) of the relevant settings.
    """
    cur = conn.cursor()
    try:
        _set(cur, "work_mem", work_mem)
        _set(cur, "effective_cache_size", effective_cache_size)
        _set(cur, "max_parallel_workers", int(max_parallel_workers))
        _set(cur, "max_parallel_workers_per_gather", int(workers_per_gather) if parallel else 0)
        if jit in ("on", "off"):
            _set(cur, "jit", jit)
        _set(cur, "enable_memoize", "on" if memoize else "off")
        if statement_timeout_s:
            _set(cur, "statement_timeout", f"{int(round(statement_timeout_s * 1000))}ms")
        return show_settings(conn)
    finally:
        cur.close()


SHOWN_SETTINGS = [
    "server_version", "shared_buffers", "work_mem", "effective_cache_size",
    "max_worker_processes", "max_parallel_workers", "max_parallel_workers_per_gather",
    "jit", "enable_memoize", "statement_timeout", "default_statistics_target",
    "session_preload_libraries", "shared_preload_libraries", "pg_hint_plan.enable_hint",
    "geqo_threshold", "join_collapse_limit", "random_page_cost",
]


def show_settings(conn) -> dict:
    out = {}
    cur = conn.cursor()
    for name in SHOWN_SETTINGS:
        try:
            cur.execute(f"SHOW {name}")
            out[name] = cur.fetchone()[0]
        except psycopg2.Error:
            out[name] = None
    try:
        cur.execute("SELECT pg_jit_available()")
        out["jit_available"] = bool(cur.fetchone()[0])
    except psycopg2.Error:
        out["jit_available"] = None
    try:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'pg_hint_plan'")
        row = cur.fetchone()
        out["pg_hint_plan_extversion"] = row[0] if row else None
    except psycopg2.Error:
        out["pg_hint_plan_extversion"] = None
    cur.close()
    return out


def reset_cache(cmd: str | None = None) -> bool:
    """Optional cache reset. No-op (returns False) unless a shell command is given, e.g.
    ``--reset-cache-cmd 'docker restart corrbound-pg13 && sleep 10'``. Never uses sudo itself."""
    cmd = cmd if cmd is not None else os.environ.get("CORRBOUND_PG_RESET_CACHE_CMD", "")
    if not cmd:
        return False
    subprocess.run(cmd, shell=True, check=True)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# hints / execution
# ─────────────────────────────────────────────────────────────────────────────
def make_sql_count_star(query: str) -> str:
    """SELECT * FROM -> SELECT COUNT(*) FROM (as in the paper's runs)."""
    return re.sub(r"^\s*SELECT\s+\*\s+FROM", "SELECT COUNT(*) FROM", query, count=1, flags=re.IGNORECASE)


class JoinHint:
    """Row-count hint for a set of aliases (kept from the LpBound code base)."""

    def __init__(self, tables, rowEstimate):
        self.tables = list(tables)
        self.rowEstimate = rowEstimate

    def rows(self) -> str:
        est = float(self.rowEstimate)
        est = min(max(est, 1.0), float(MAX_HINT_ROWS))
        return f"{est:.0f}"

    def to_pg_hint(self) -> str:
        return "Rows(" + " ".join(t.lower() for t in self.tables) + " #" + self.rows() + ")"


def format_hint_block(hints) -> str:
    """List[JoinHint] -> '/*+\\nRows(...)\\n...*/\\n' ('' for no hints)."""
    if not hints:
        return ""
    return "/*+\n" + "\n".join(h.to_pg_hint() for h in hints) + "\n*/\n"


def error_info(e: Exception, conn=None) -> dict:
    """SQLSTATE, first line of the message and whether the connection is gone (server crash,
    restart, terminated backend), for recording a failed query."""
    diag = getattr(e, "diag", None)
    msg = (getattr(diag, "message_primary", None) or str(e)).strip()
    msg = (msg.splitlines() or [type(e).__name__])[0]
    return {"sqlstate": getattr(e, "pgcode", None) or "", "error": msg,
            "connection_lost": bool(conn is not None and conn.closed)}


def execute_timed(conn, sql: str, hints=None):
    """Run ``hint block + sql``, fetch the result, return (seconds, status, result).

    status is 'ok', 'timeout' (statement_timeout hit; seconds = elapsed until cancel) or
    'error' (any other database error; result = :func:`error_info` dict, e.g. out of shared
    memory or a lost connection).
    The time includes planning and execution (client wall clock), as in the paper's code.
    """
    query = format_hint_block(hints) + sql
    cur = None
    t0 = time.perf_counter()
    try:
        cur = conn.cursor()
        cur.execute(query)
        res = cur.fetchall()
        dt = time.perf_counter() - t0
        return dt, "ok", res
    except psycopg2.errors.QueryCanceled:
        dt = time.perf_counter() - t0
        return dt, "timeout", None
    except psycopg2.Error as e:
        return time.perf_counter() - t0, "error", error_info(e, conn)
    finally:
        if cur is not None and not cur.closed and not conn.closed:
            cur.close()


def explain(conn, sql: str, hints=None, analyze: bool = False) -> dict:
    """EXPLAIN [(ANALYZE,] FORMAT JSON) with the hint block in front. Returns the top dict
    (keys 'Plan', 'Planning Time', 'Execution Time', ...)."""
    opts = "ANALYZE, FORMAT JSON" if analyze else "FORMAT JSON"
    query = format_hint_block(hints) + f"EXPLAIN ({opts}) " + sql
    cur = conn.cursor()
    try:
        cur.execute(query)
        res = cur.fetchone()[0]
        if isinstance(res, str):
            import json

            res = json.loads(res)
        return res[0]
    finally:
        cur.close()


# ─────────────────────────────────────────────────────────────────────────────
# plan summaries (Table 3)
# ─────────────────────────────────────────────────────────────────────────────
JOIN_NODES = {"Nested Loop": "NL", "Hash Join": "HASH", "Merge Join": "MERGE"}


def _leaf_order(node) -> list:
    """Aliases in join order: at every join the side holding the larger intermediate comes
    first (so a hash join building on the intermediate still lists the intermediate first,
    as in the paper's Table 3); ties keep outer before inner."""
    if "Alias" in node:
        return [node["Alias"]]
    kids = node.get("Plans", [])
    if node["Node Type"] in JOIN_NODES and len(kids) >= 2:
        o, i = _leaf_order(kids[0]), _leaf_order(kids[1])
        return i + o if len(i) > len(o) else o + i
    out = []
    for k in kids:
        out += _leaf_order(k)
    return out


def summarize_plan(explain_json: dict) -> dict:
    """Join order, join operators (bottom-up) and per-join estimated/actual rows.

    Operator labels follow the paper's Table 3: NL, HASH(<build-side aliases>), MERGE. A 'p' prefix
    marks a join that runs in parallel workers on a partial (divided) input, i.e. below a Gather
    with a parallel-aware node on its outer path (e.g. a hash join probing a Parallel Seq Scan, or
    a Parallel Hash Join); joins that every worker repeats in full (e.g. inside a per-worker hash
    build) are not marked. 'parallel_hash' in the details = shared Parallel Hash.
    """
    root = explain_json.get("Plan", explain_json)
    joins = []
    flags = {"gather": False, "memoize": False, "materialize": False}

    def walk(node, under_gather) -> bool:
        """Returns True if the node's output is partial (per-worker share of the rows)."""
        nt = node["Node Type"]
        if nt in ("Gather", "Gather Merge"):
            flags["gather"] = True
            under_gather = True
        if nt == "Memoize":
            flags["memoize"] = True
        if nt == "Materialize":
            flags["materialize"] = True
        kids = node.get("Plans", [])
        kid_partial = [walk(k, under_gather) for k in kids]
        if nt in ("Gather", "Gather Merge"):
            partial = False
        elif node.get("Parallel Aware"):
            partial = True
        else:
            partial = bool(kid_partial and kid_partial[0])
        if nt in JOIN_NODES and len(kids) >= 2:
            outer, inner = _leaf_order(kids[0]), _leaf_order(kids[1])
            op = JOIN_NODES[nt]
            if op == "HASH":
                op = f"HASH({','.join(inner)})"
            if partial:
                op = "p" + op
            loops = node.get("Actual Loops")
            joins.append({
                "operator": op,
                "node_type": nt,
                "outer": outer,
                "inner": inner,
                "relations": sorted(outer + inner),
                "parallel": partial,
                "parallel_hash": bool(node.get("Parallel Aware")) and nt == "Hash Join",
                "under_gather": under_gather,
                "plan_rows": node.get("Plan Rows"),
                "actual_rows": node.get("Actual Rows"),
                "actual_loops": loops,
                "actual_total_rows": (node.get("Actual Rows") or 0) * (loops or 1) if loops is not None else None,
            })
        return partial

    walk(root, False)
    order = _leaf_order(root)
    return {
        "join_order": ",".join(order),
        "join_operators": ", ".join(j["operator"] for j in joins),
        "joins": joins,
        "has_gather": flags["gather"],
        "has_memoize": flags["memoize"],
        "has_materialize": flags["materialize"],
        "planning_time_ms": explain_json.get("Planning Time"),
        "execution_time_ms": explain_json.get("Execution Time"),
    }


def top_join_rows(explain_json: dict):
    """Plan Rows of the top-most join node (used to check that the full-query hint applied)."""
    stack = [explain_json.get("Plan", explain_json)]
    while stack:
        node = stack.pop(0)
        if node["Node Type"] in JOIN_NODES:
            return node.get("Plan Rows")
        stack.extend(node.get("Plans", []))
    return None


# ─────────────────────────────────────────────────────────────────────────────
# backwards-compatible wrapper of the LpBound experiment API
# ─────────────────────────────────────────────────────────────────────────────
class DatabaseConnection:
    def __init__(self, pgConnection, dbName):
        self.conn = pgConnection
        self.dbName = dbName

    def reset(self):
        self.conn.close()
        self.conn = connect(dbname=self.dbName)

    def executeQueryWithHints(self, sql, hints=(), countStar=False):
        if countStar:
            sql = make_sql_count_star(sql)
        seconds, status, res = execute_timed(self.conn, sql, list(hints))
        if status == "error":
            raise RuntimeError(f"query failed: SQLSTATE {res['sqlstate']}: {res['error']}")
        return seconds

    def close(self):
        self.conn.close()


def create_db_conn(dbName=None) -> DatabaseConnection:
    conn = connect(dbname=dbName)
    return DatabaseConnection(conn, connection_params(dbname=dbName)["dbname"])
