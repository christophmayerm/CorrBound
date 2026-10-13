"""Shared style constants and result-file helpers for make_figures.py,
make_tables.py and compare_with_paper.py.

Not a CLI. Imported by the three scripts (they put scripts/ on sys.path).

Result resolution rule:
  * --source paper      : every input comes from results/paper.
  * --source reproduced : inputs produced by our own experiments come from
                          --results-dir (default results/reproduced); if a file is
                          missing there, it falls back to results/paper (per file).
                          Competitor estimators, true cardinalities and numbers that
                          only exist in the paper PDF ALWAYS come from results/paper.
Every lookup is recorded so the scripts can print / write a provenance log.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER_DIR_DEFAULT = REPO / "results" / "paper"
REPRO_DIR_DEFAULT = REPO / "results" / "reproduced"

# ----------------------------------------------------------------------------
# Environment (set inside the scripts, never by the user)
# ----------------------------------------------------------------------------


def set_env() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("CORRBOUND_MODE", "lpbound")  # plotting never builds tensors
    os.environ.setdefault("MPLBACKEND", "Agg")


def load_avg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def uptime_str() -> str:
    try:
        return subprocess.run(["uptime"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# ----------------------------------------------------------------------------
# Paper settings
# ----------------------------------------------------------------------------
BENCH_LABEL = {"joblight": "JOBlight", "stats": "STATS", "sm": "SM"}
N_QUERIES = {"joblight": 70, "stats": 146, "dblp": 400}
FIG1_R = {"joblight": 250000, "stats": 15000}  # CorrBound-d ranks used in Fig 1 / Table 1/2
SKETCH_COLS = {"joblight": 4096, "stats": 512}  # CorrBound-s 5 x cols
R_EXACT = 9000000  # CorrBound-e == rank 9M
FIG4_RANKS = [50000, 100000, 250000, 500000, 750000, 1000000, 9000000]
FIG4_FULL_RANK = 2528312

# Estimators we (re)compute ourselves; everything else is a shipped competitor.
OURS = {"lpbound", "corrbound_d", "corrbound_s", "corrbound_e"}

LABELS = {
    "lpbound": "LpBound",
    "safebound": "SafeBound",
    "corrbound_d": "CorrBound-d",
    "corrbound_s": "CorrBound-s",
    "corrbound_e": "CorrBound-e",
    "ucisketch": "UCISketch",
    "postgres": "Postgres",
    "dbx": "DBX",
    "duckdb": "DuckDB",
    "factorjoin": "FactorJoin",
    "bayescard": "BayesCard",
    "deepdb": "DeepDB",
    "truecardinality": "TrueCard",
}

# ----------------------------------------------------------------------------
# Style (matplotlib only)
# ----------------------------------------------------------------------------
SET2 = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3"]

# Fig 1: order, grouping, colours (Set2 cycled over the 12 estimators as in the paper)
FIG1_GROUPS = [
    ("Pessimistic", ["lpbound", "safebound"]),
    ("CorrBound", ["corrbound_d", "corrbound_s", "corrbound_e"]),
    ("UCI-Sketch", ["ucisketch"]),
    ("Traditional", ["postgres", "dbx", "duckdb"]),
    ("PGM-based", ["factorjoin", "bayescard", "deepdb"]),
]
FIG1_ORDER = [m for _, ms in FIG1_GROUPS for m in ms]
FIG1_COLOR = {m: SET2[i % len(SET2)] for i, m in enumerate(FIG1_ORDER)}
GROUP_HATCH = {"Pessimistic": "", "CorrBound": "xx", "UCI-Sketch": "----", "Traditional": "....", "PGM-based": "///"}
GROUP_BG = {
    "Pessimistic": "#9fd3e0",
    "CorrBound": "#f5f5c0",
    "UCI-Sketch": "#fbd5dc",
    "Traditional": "#d9d9d9",
    "PGM-based": "#cfeab0",
}

# Fig 2 (notebook accuracy_cyclic.py, cell 9)
FIG2_ESTIMATORS = ["corrbound_e", "lpbound", "dbx", "duckdb", "postgres"]
FIG2_COLOR = {"corrbound_e": "#A6D854", "lpbound": "#66C2A5", "postgres": "#E5C494", "dbx": "#B3B3B3", "duckdb": "#FC8D62"}
FIG2_HATCH = {"corrbound_e": "xxx", "lpbound": "", "postgres": "...", "dbx": "...", "duckdb": "..."}

# Fig 3 (notebook sketch_special_settings.py: seaborn Blues/Reds shades)
FIG3_SERIES = [  # (estimator, bins, label, colour)
    ("corrbound_s", 10000, "CorrBound-s (5x10k)", "#89bedc"),
    ("ucisketch", 10000, "UCISketch (5x10k)", "#fc8161"),
    ("ucisketch", 100000, "UCISketch (5x100k)", "#f44f39"),
    ("ucisketch", 1000000, "UCISketch (5x1M)", "#d52221"),
]

# Fig 4 (_analysis/corrbound.ipynb gradient)
FIG4_COLORS = ["#e3f2fd", "#90caf9", "#1976d2", "#c8e6c8", "#66bb6a", "#2e7d32", "#1b5e20"]

# Fig 5 (paper figure: default matplotlib tab colours)
FIG5_METHODS = [("corrbound_d", "CorrBound-d", "#1f77b4"), ("lpbound", "LpBound", "#ff7f0e"), ("postgres", "PostgreSQL", "#2ca02c")]
FIG5_BUCKETS = [(0, 0.1, "≤ 0.1s"), (0.1, 1, "(0.1s, 1s]"), (1, 10, "(1s, 10s]"), (10, 100, "(10s, 100s]"), (100, float("inf"), "> 100s")]


def apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "legend.title_fontsize": 7,
            "hatch.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 200,
            "figure.dpi": 100,
        }
    )


def lighten(color: str, amount: float = 0.4):
    import colorsys

    import matplotlib.colors as mc

    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(color))
    return colorsys.hls_to_rgb(h, 1 - amount * (1 - l), s)


# ----------------------------------------------------------------------------
# Result resolution with provenance
# ----------------------------------------------------------------------------


def rel(p: Path | str | None) -> str | None:
    if p is None:
        return None
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def is_under(p: Path | str, d: Path | str) -> bool:
    """True if path p lies inside directory d (after resolving both)."""
    try:
        Path(p).resolve().relative_to(Path(d).resolve())
        return True
    except ValueError:
        return False


def _has_rows(p: Path) -> bool:
    """False for an empty file or a CSV with only a header (e.g. a run that just started)."""
    try:
        if p.stat().st_size == 0:
            return False
        if p.suffix == ".csv":
            with open(p) as f:
                return sum(1 for line, _ in zip(f, range(2)) if line.strip()) >= 2
    except OSError:
        return False
    return True


class Resolver:
    """Finds result files for a source and records where each one came from."""

    def __init__(self, source: str, results_dir: Path | str = REPRO_DIR_DEFAULT, paper_dir: Path | str = PAPER_DIR_DEFAULT):
        assert source in ("paper", "reproduced"), source
        self.source = source
        self.paper_dir = Path(paper_dir).resolve()
        self.repro_dir = Path(results_dir).resolve()
        self.records: list[dict] = []

    @property
    def main_dir(self) -> Path:
        return self.paper_dir if self.source == "paper" else self.repro_dir

    def find(self, *candidates: str, competitor: bool = False, fallback: bool = True, paper_candidates: tuple[str, ...] | None = None):
        """Return (path, origin) for the first existing candidate, or (None, 'missing').

        origin is 'reproduced', 'paper' (source=paper or competitor) or 'paper-fallback'.
        paper_candidates: alternative relative paths to try in results/paper (default = candidates).
        """
        if self.source == "reproduced" and not competitor:
            for c in candidates:
                p = self.repro_dir / c
                if p.exists() and _has_rows(p):
                    return p, "reproduced"
            if not fallback:
                return None, "missing"
        for c in paper_candidates or candidates:
            p = self.paper_dir / c
            if p.exists():
                if self.source == "reproduced" and not competitor:
                    return p, "paper-fallback"
                return p, "paper"
        return None, "missing"

    def record(self, item: str, what: str, path, origin: str, **extra) -> dict:
        r = {"item": item, "what": what, "file": rel(path), "origin": origin}
        r.update(extra)
        self.records.append(r)
        return r


def fmt_record(r: dict) -> str:
    extra = ""
    if r.get("n") is not None:
        extra = f" ({r['n']}/{r['n_expected']} queries)" if r.get("n_expected") else f" (n={r['n']})"
    if r.get("note"):
        extra += f" [{r['note']}]"
    return f"  [{r['item']}] {r['what']:<34s} {r['origin']:<15s} {r['file']}{extra}"


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------


def estimate_column(df) -> str:
    cols = list(df.columns)
    for c in cols:
        if c.lower().endswith("_estimate"):
            return c
    for c in cols:
        if c.lower() in ("estimate", "estimation", "est"):
            return c
    if len(cols) >= 2:
        return cols[1]
    raise ValueError(f"no estimate column in {cols}")


def load_estimates(path):
    """Series of estimates indexed by QueryID (int) or query name (str)."""
    import pandas as pd

    df = pd.read_csv(path)
    key = "QueryID" if "QueryID" in df.columns else ("query" if "query" in df.columns else df.columns[0])
    col = estimate_column(df.drop(columns=[key]))
    s = pd.to_numeric(df[col], errors="coerce")
    s.index = df[key]
    s.index.name = "query"
    return s[~s.index.duplicated(keep="last")]


def est_error(est, true):
    """Paper metric: max(1, est) / max(1, true); negative estimates count as 1."""
    import numpy as np

    est = np.asarray(est, dtype=float)
    true = np.asarray(true, dtype=float)
    return np.maximum(1.0, est) / np.maximum(1.0, true)


def errors_vs_truth(est, truth):
    """Align two Series on their index and return the error Series (NaN rows dropped)."""
    import pandas as pd

    j = pd.concat([est.rename("est"), truth.rename("true")], axis=1, join="inner").dropna()
    return pd.Series(est_error(j["est"], j["true"]), index=j.index)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def gip_mean_ms(path) -> float | None:
    d = load_json(path)
    if isinstance(d, dict):
        if d.get("mean_ms") is not None:
            return float(d["mean_ms"])
        for k in ("per_query_seconds", "dot_product_estimation_time"):
            if k in d and d[k]:
                v = [float(x) for x in d[k]]
                return 1000.0 * sum(v) / len(v)
    if isinstance(d, list) and d:
        return 1000.0 * sum(map(float, d)) / len(d)
    return None


def deep_get(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, dict) and str(k) in d:
            d = d[str(k)]
        else:
            return default
    return d


def first_number(d, keys) -> tuple[float | None, str | None]:
    """First numeric value among dotted keys ('a.b') in dict d."""
    for k in keys:
        v = deep_get(d, *k.split("."))
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v), k
    return None, None


def corrbound_d_space_mib(sizes: dict, R: int, prefer_paper: bool = False) -> tuple[float | None, str | None]:
    """k-way pickle(R) + two-way SVD pickle in MB of 2^20 bytes, from a sizes.json."""
    R = str(R)
    if prefer_paper:
        v = deep_get(sizes, "paper_reported_mb", R)
        if isinstance(v, (int, float)):
            return float(v), "paper_reported_mb"
    for key in ("corrbound_d_total_mib", "corrbound_d_total"):
        v = deep_get(sizes, key, R)
        if isinstance(v, dict):
            v = v.get("mib")
        if isinstance(v, (int, float)):
            return float(v), key
    kw = deep_get(sizes, "k_way", R)
    tw = sizes.get("two_way_svd") if isinstance(sizes, dict) else None
    if isinstance(kw, dict) and isinstance(tw, dict):
        a = kw.get("mib") or (kw.get("bytes", 0) / 2**20 if kw.get("bytes") else None)
        b = tw.get("mib") or (tw.get("bytes", 0) / 2**20 if tw.get("bytes") else None)
        if a is not None and b is not None:
            return float(a) + float(b), "k_way+two_way_svd"
    return None, None


def paper_numbers(paper_dir: Path | str = PAPER_DIR_DEFAULT) -> dict:
    p = Path(paper_dir) / "paper_numbers.json"
    return load_json(p) if p.exists() else {}


# Table 3 of the paper (JOBlight-Q68), transcribed from CorrBound.pdf p. 23 because
# results/paper/paper_numbers.json has no Table-3 entry. Used only when no
# q68_plans.json exists.
PAPER_TABLE3 = [
    {"estimator": "truecardinality", "parallel": False, "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, NL", "time_s": 0.186},
    {"estimator": "corrbound_d", "parallel": False, "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, HASH(mk,t,ci,mi)", "time_s": 0.409},
    {"estimator": "lpbound", "parallel": False, "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, HASH(mc)", "time_s": 0.759},
    {"estimator": "postgres", "parallel": False, "join_order": "mk,mc,t,mi,ci", "join_operators": "NL, NL, NL, NL", "time_s": 4.291},
    {"estimator": "truecardinality", "parallel": True, "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, NL", "time_s": 0.194},
    {"estimator": "corrbound_d", "parallel": True, "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, pHASH(mk,t,ci,mi)", "time_s": 0.459},
    {"estimator": "lpbound", "parallel": True, "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, pHASH(mc)", "time_s": 0.675},
    {"estimator": "postgres", "parallel": True, "join_order": "mk,mc,t,mi,ci", "join_operators": "NL, NL, NL, NL", "time_s": 4.268},
]


def resolve_value(res: "Resolver", relpaths, extract, competitor: bool = False):
    """Value-level fallback: extract(path) on the first file that yields a value.

    Tries --results-dir first (source=reproduced), then results/paper. Returns
    (value, origin, path) with origin in reproduced | paper | paper-fallback | missing.
    """
    if isinstance(relpaths, str):
        relpaths = [relpaths]
    if res.source == "reproduced" and not competitor:
        for rp in relpaths:
            p = res.repro_dir / rp
            if p.exists():
                try:
                    v = extract(p)
                except Exception:  # noqa: BLE001  (partial / in-progress file)
                    v = None
                if v is not None:
                    return v, "reproduced", p
    for rp in relpaths:
        p = res.paper_dir / rp
        if p.exists():
            try:
                v = extract(p)
            except Exception:  # noqa: BLE001
                v = None
            if v is not None:
                return v, ("paper-fallback" if res.source == "reproduced" and not competitor else "paper"), p
    return None, "missing", None
