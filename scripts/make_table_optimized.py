#!/usr/bin/env python
"""LaTeX table: per-query estimation time of CorrBound-d, the paper's Table 1 vs. the optimized native path.

Reads   <results-dir>/estimation_time_optimized/{joblight,stats}/summary.json
        (written by scripts/run_estimation_optimized.py),
        <results-dir>/accuracy_acyclic/<bench>/gip_time_corrbound_d_<bench>_R<R>.json and
        <results-dir>/estimation_time/<bench>/summary_<bench>.json (the GIP and LP of Table 1),
        and results/paper/paper_numbers.json
Writes  tables/table_optimized_vs_paper.tex   (booktabs; \\input-able, no other packages needed)

Rows per benchmark:
  Paper, Table 1               the GIP + LP values printed in the paper's Table 1;
  Reproduced, Table 1 method   the GIP + LP cells of this package's Table 1 (GIP kernel time,
                               C++ HiGHS LP), from the same results directory;
  Optimized native path        parse, fetch, corr (intra-relation correlation norms), GIP, LP and
                               total of scripts/run_estimation_optimized.py;
  Speedup                      GIP+LP of the paper's Table 1 divided by the optimized
                               path's GIP+LP and total.
Columns (ms, mean over queries): parse, fetch, corr, GIP, LP (all subqueries in parallel, C++ HiGHS),
GIP+LP (the metric of Table 1) and total. summary.json also records the wall time of the Python
implementation including Python overhead (paper_path_measured); it is not a row of this table.

    .venv/bin/python scripts/make_table_optimized.py [--results-dir results/reproduced] [--check-compile]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCHES = [("joblight", "JOBlight"), ("stats", "STATS")]
FIG1_R = {"joblight": 250000, "stats": 15000}


def fnum(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    if x <= 0:
        return "0"
    dec = max(0, -math.floor(math.log10(x)) + 1)      # 2 significant digits
    return f"{x:.{dec}f}"


def tex_sci(x: float) -> str:
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    return f"${x / 10**e:.1f}\\times10^{{{e}}}$"


def fspeed(a, b) -> str:
    if a is None or b is None or b <= 0 or (isinstance(a, float) and math.isnan(a)):
        return "--"
    s = a / b
    return (f"{s:.0f}" if s >= 10 else f"{s:.1f}") + r"$\times$"


def mean(d: dict, key: str):
    v = d.get(key)
    return v.get("mean") if isinstance(v, dict) else None


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def table1_values(results_dir: Path, bench: str, R) -> dict:
    """GIP and LP of this package's Table 1 for CorrBound-d (the cells make_tables.py shows)."""
    out = {"gip": None, "lp": None, "gip_threads": None, "gip_n_best": None, "lp_threads": None}
    g = _load(results_dir / "accuracy_acyclic" / bench / f"gip_time_corrbound_d_{bench}_R{R}.json")
    if isinstance(g, dict):
        v = g.get("mean_ms")
        if v is None and g.get("per_query_seconds"):
            v = 1000.0 * sum(map(float, g["per_query_seconds"])) / len(g["per_query_seconds"])
        out.update(gip=v, gip_threads=g.get("threads"), gip_n_best=g.get("n_best"))
    s = _load(results_dir / "estimation_time" / bench / f"summary_{bench}.json")
    e = s.get("corrbound_d") if isinstance(s, dict) else None
    if isinstance(e, dict):
        for k in ("lp_ms_mean_over_queries", "lp_ms_mean", "lp_ms"):
            if isinstance(e.get(k), (int, float)):
                out["lp"] = float(e[k])
                break
        out["lp_threads"] = e.get("threads")
    return out


def _sum(a, b):
    return a + b if a is not None and b is not None else None


def rows_for(bench: str, label: str, summ: dict | None, paper: dict | None, t1: dict) -> tuple[list[list[str]], dict]:
    cells = []
    info = {}
    p_gl = None
    if paper:
        g, l = paper.get("gip"), paper.get("lp")
        p_gl = _sum(g, l)
        cells.append([label, r"Paper, Table~1", "--", "--", "--", fnum(g), fnum(l), fnum(p_gl), "--"])
    r_gl = _sum(t1.get("gip"), t1.get("lp"))
    if t1.get("gip") is not None or t1.get("lp") is not None:
        cells.append(["", r"Reproduced, Table~1 method$^{b}$", "--", "--", "--", fnum(t1.get("gip")),
                      fnum(t1.get("lp")), fnum(r_gl), "--"])
    if summ is None:
        cells.append(["", r"Optimized native path", r"\multicolumn{7}{c}{\emph{not run}}"])
    else:
        nat = summ["optimized_native"]
        lp = mean(nat, "lp_ms_parallel")
        n = {k: mean(nat, k) for k in ("parse_ms", "fetch_ms", "corr_ms", "gip_ms")}
        n_tot = mean(nat, "total_ms")
        n_gl = _sum(n["gip_ms"], lp)
        cells.append(["", r"Optimized native path$^{a}$", fnum(n["parse_ms"]), fnum(n["fetch_ms"]), fnum(n["corr_ms"]),
                      fnum(n["gip_ms"]), fnum(lp) if lp is not None else "pending", fnum(n_gl), fnum(n_tot)])
        if p_gl is not None:
            cells.append(["", r"Speedup vs.\ paper", "", "", "", "", "", fspeed(p_gl, n_gl), fspeed(p_gl, n_tot)])
        est = summ.get("estimates", {})
        info = {"n": summ.get("n_queries"), "maxrel": est.get("max_rel_diff_vs_paper_path_same_run"),
                "load": summ.get("load", {}), "threads": summ.get("threads", {}),
                "lp_status": summ.get("lp", {}).get("status"), "quick": summ.get("quick"),
                "py_parse": mean(nat, "python_joingraph_parse_for_lp_ms")}
    info["t1"] = t1
    cells[0][0] = label
    return cells, info


def _collect(results_dir: Path, paper_numbers: Path):
    try:
        pn = json.loads(paper_numbers.read_text())["table1_estimation_time_ms"]["corrbound_d"]
    except Exception:  # noqa: BLE001
        pn = {}
    out = []
    for bench, label in BENCHES:
        f = results_dir / "estimation_time_optimized" / bench / "summary.json"
        summ = json.loads(f.read_text()) if f.exists() else None
        R = (summ or {}).get("R") or FIG1_R[bench]
        cells, info = rows_for(bench, label, summ, pn.get(bench), table1_values(results_dir, bench, R))
        out.append((label, cells, info))
    return out


def build_tex(results_dir: Path, paper_numbers: Path) -> str:
    body, infos = [], {}
    for label, cells, info in _collect(results_dir, paper_numbers):
        infos[label] = info
        if body:
            body.append(r"\midrule")
        body += ["    " + " & ".join(c) + r" \\" for c in cells]

    notes = []
    loads = []
    py_parse = []
    for label, info in infos.items():
        if info.get("n") is None:
            continue
        mr = info.get("maxrel")
        notes.append(f"{label}: {info['n']} queries" + ("" if not info.get("quick") else " (quick subset)") +
                     (f", max.\\ relative difference {tex_sci(mr)}" if mr is not None else ""))
        ld = info["load"]
        snaps = [ld.get("before"), ld.get("after_lp")] + list((ld.get("after_passes") or {}).values())
        loads += [x["loadavg_1_5_15"][0] for x in snaps if isinstance(x, dict) and x.get("loadavg_1_5_15")]
        if isinstance(info.get("py_parse"), (int, float)):
            py_parse.append(info["py_parse"])
    est_note = ("; ".join(notes) + "; ") if notes else ""
    n_full = {"JOBlight": 70, "STATS": 146}
    part = [f"{lab}: {i['n']} of {n_full.get(lab, '?')}" for lab, i in infos.items()
            if isinstance(i.get("n"), int) and i["n"] < n_full.get(lab, 0)]
    scope = ("mean over all queries of the workload" if not part else
             r"\textbf{partial run}, mean over " + ", ".join(part) + " queries only")
    if loads:
        lo, hi = f"{min(loads):.0f}", f"{max(loads):.0f}"
        load_note = f"shared machine (load average {lo if lo == hi else lo + '--' + hi} from other jobs)"
    else:
        load_note = "shared machine"
    if py_parse:
        lo, hi = f"{min(py_parse):.1f}", f"{max(py_parse):.1f}"
        parse_note = f" ({lo if lo == hi else lo + '--' + hi}~ms)"
    else:
        parse_note = ""
    t1s = [i["t1"] for i in infos.values() if i.get("t1")]
    any_measured = any(i.get("n") is not None for i in infos.values())
    footnotes = _footnotes(est_note, load_note, t1s, any_measured)
    return rf"""% Generated by scripts/make_table_optimized.py from
% {results_dir.relative_to(REPO) if results_dir.is_relative_to(REPO) else results_dir}/estimation_time_optimized/{{joblight,stats}}/summary.json
% (scripts/run_estimation_optimized.py), the Table 1 inputs of the same directory and results/paper/paper_numbers.json.
% Needs \usepackage{{booktabs}}.
\begin{{table}}[t]
  \centering
  \footnotesize
  \setlength{{\tabcolsep}}{{2pt}}
  \caption{{Per-query estimation time of CorrBound-d (ms, {scope}): the paper's Table~1, the same
  measurement in this package, and the optimized native path, which computes the same estimates.
  LP = build+solve of the LPs of the query and all its connected subqueries, solved in parallel
  by the C++ HiGHS runner (the same LPs and the same runner in both reproduced rows).
  GIP+LP is the metric of Table~1. Total = sum of the separately timed parts of the optimized path; it
  excludes the Python query parse that the LP construction still needs{parse_note}.
  Speedup = GIP+LP of the paper's Table~1 divided by the optimized path's GIP+LP and Total.}}
  \label{{tab:optimized-vs-paper}}
  \begin{{tabular}}{{@{{}}llrrrrrrr@{{}}}}
    \toprule
    & & Parse & Fetch & Corr & GIP & LP & GIP+LP & Total \\
    \midrule
{chr(10).join(body)}
    \bottomrule
  \end{{tabular}}

{footnotes}
\end{{table}}
"""


def _footnotes(est_note: str, load_note: str, t1s: list[dict], any_measured: bool) -> str:
    parts = []
    if any_measured:
        parts.append(rf"""$^{{a}}$Native C (\texttt{{libcorrnative.so}}): SQL parsing, statistics/MCV/histogram lookup and
  generalized inner products in one call; correlation norms from an in-memory index of the
  \texttt{{corr\_norms}} table. The estimates are identical to the Python implementation on the same
  statistics up to the float32 rounding of the 2-way SVD inner products
  ({est_note}see \texttt{{docs/OPTIMIZED\_PIPELINE.md}}). Best-of-$N$ per query and step; {load_note}.""")
    if any(t.get("gip") is not None or t.get("lp") is not None for t in t1s):
        t = next(t for t in t1s if t.get("gip") is not None or t.get("lp") is not None)
        gth = f"{t['gip_threads']} thread{'s' if t['gip_threads'] != 1 else ''}, " if t.get("gip_threads") else ""
        gnb = f"fastest of {t['gip_n_best']} warm calls per query" if t.get("gip_n_best") else "per query"
        lth = f" with {t['lp_threads']} threads" if t.get("lp_threads") else ""
        parts.append(rf"""$^{{b}}$The GIP and LP cells of this package's Table~1: GIP = kernel time of the generalized inner
  products (native C kernels, {gth}{gnb}; \texttt{{gip\_time\_*.json}}), LP = the C++ HiGHS runner{lth}
  (\texttt{{summary\_<bench>.json}}); see \texttt{{docs/ESTIMATION\_TIME.md}}.""")
    if not parts:
        return ""
    return "  \\smallskip\n  \\parbox{\\linewidth}{\\footnotesize\n  " + "\n  ".join(parts) + "}"


def build_markdown(results_dir: Path, paper_numbers: Path) -> str:
    """The same rows as a Markdown table (for docs/OPTIMIZED_PIPELINE.md)."""
    out = ["| benchmark | row | parse | fetch | corr | GIP | LP | GIP+LP | total |", "|---|---|---|---|---|---|---|---|---|"]
    for _, cells, _ in _collect(results_dir, paper_numbers):
        for c in cells:
            c = [x.replace(r"$\times$", "x").replace("$^{a}$", "").replace("$^{b}$", "").replace("~", " ")
                 .replace(r"\ ", " ").replace(r"\multicolumn{7}{c}{\emph{not run}}", "not run") for x in c]
            out.append("| " + " | ".join(c) + " |")
    return "\n".join(out)


def check_compile(tex: Path) -> bool:
    exe = shutil.which("pdflatex")
    if not exe:
        print("pdflatex not found; skipping the compile check")
        return True
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "wrapper.tex"
        w.write_text("\\documentclass{article}\n\\usepackage{booktabs}\n\\begin{document}\n"
                     f"\\input{{{tex.resolve()}}}\n\\end{{document}}\n")
        r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", w.name], cwd=d,
                           capture_output=True, text=True)
        log = (Path(d) / "wrapper.log").read_text(errors="replace") if (Path(d) / "wrapper.log").exists() else ""
        ok = r.returncode == 0 and (Path(d) / "wrapper.pdf").exists()
        overfull = [l for l in log.splitlines() if l.startswith("Overfull")]
        print(f"pdflatex compile check: {'OK' if ok else 'FAILED'}" + (f"; {len(overfull)} overfull box(es): "
                                                                      f"{overfull[:2]}" if overfull else ""))
        if not ok:
            print(r.stdout[-1500:])
        return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=None, help="default results/reproduced")
    ap.add_argument("--out", default=None, help="default tables/table_optimized_vs_paper.tex")
    ap.add_argument("--paper-numbers", default=None, help="default results/paper/paper_numbers.json")
    ap.add_argument("--check-compile", action="store_true", help="compile the table standalone with pdflatex")
    ap.add_argument("--markdown", action="store_true", help="also print the table as Markdown")
    a = ap.parse_args(argv)
    results_dir = Path(a.results_dir).resolve() if a.results_dir else REPO / "results/reproduced"
    out = Path(a.out).resolve() if a.out else REPO / "tables/table_optimized_vs_paper.tex"
    pnum = Path(a.paper_numbers).resolve() if a.paper_numbers else REPO / "results/paper/paper_numbers.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_tex(results_dir, pnum))
    print(f"wrote {out}")
    if a.markdown:
        print(build_markdown(results_dir, pnum))
    if a.check_compile and not check_compile(out):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
