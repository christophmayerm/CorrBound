#!/usr/bin/env python3
"""Compare every reproduced result file with the shipped paper result and write COMPARISON.md.

    python scripts/compare_with_paper.py                          # results/reproduced vs results/paper
    python scripts/compare_with_paper.py --results-dir /tmp/x     # another reproduced tree

For each file present under --results-dir it reports:
  * accuracy CSVs of the figures (acyclic, cyclic, pre-filtered sketches): #queries compared,
    median estimation error (max(1,est)/max(1,true)) reproduced vs paper, max |log2 diff|
    of the estimates (on max(1,est)), #queries whose estimate differs by > 1 %;
  * GIP timing JSONs: mean ms reproduced vs the paper's number;
  * Postgres evaluation times: median relative time (method / TrueCard) per runtime bucket;
  * Table 1 and Table 2 numbers side by side (same code as make_tables.py);
  * any other file: listed as 'not compared'.
Writes <results-dir>/COMPARISON.md and prints a compact version. Numbers printed in the paper
come from results/paper/paper_numbers.json.

Diff against the authors' snapshot instead of the paper files (true cardinalities, competitor files
and paper_numbers.json still come from results/paper; writes <results-dir>/COMPARISON_vs_<name>.md):

    python scripts/compare_with_paper.py --results-dir results/quick --paper-dir results/authors_run_2026-09-24
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

ps.set_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_tables as mt  # noqa: E402


def _log2(x):
    return np.log2(np.maximum(1.0, np.asarray(x, dtype=float)))


def shipped(rel: str, paper_dir: Path) -> Path:
    """<paper_dir>/<rel>, else results/paper/<rel> (a --paper-dir snapshot has no true cardinalities)."""
    p = paper_dir / rel
    return p if p.exists() else ps.PAPER_DIR_DEFAULT / rel


def truth_for(rel: str, paper_dir: Path):
    m = re.match(r"accuracy_acyclic/(joblight|stats)/", rel) or re.match(r"sketch_prefiltered/(stats)/", rel)
    if m:
        p = shipped(f"accuracy_acyclic/{m.group(1)}/truecardinality_{m.group(1)}.csv", paper_dir)
        return p if p.exists() else None
    if rel.startswith("accuracy_cyclic/"):
        p = shipped("accuracy_cyclic/truecardinality_dblp.csv", paper_dir)
        return p if p.exists() else None
    return None


def load_keyed(path: Path) -> pd.Series:
    """Estimates keyed by QueryID or query name."""
    return ps.load_estimates(path)


def compare_estimates(rp: Path, pp: Path, tp: Path | None) -> dict:
    r, p = load_keyed(rp), load_keyed(pp)
    j = pd.concat([r.rename("r"), p.rename("p")], axis=1, join="inner").dropna()
    out = {"n_repro": int(r.notna().sum()), "n_paper": int(p.notna().sum()), "n_common": len(j)}
    if len(j):
        d = np.abs(_log2(j["r"]) - _log2(j["p"]))
        out["max_abs_log2_diff"] = float(d.max())
        rel = np.abs(j["r"] - j["p"]) / np.maximum(1.0, np.abs(j["p"]))
        out["n_diff_gt_1pct"] = int((rel > 0.01).sum())
    if tp is not None:
        t = load_keyed(tp)
        er = pd.Series(ps.est_error(*pd.concat([r, t], axis=1, join="inner").dropna().values.T))
        ep_all = pd.Series(ps.est_error(*pd.concat([p, t], axis=1, join="inner").dropna().values.T))
        jj = pd.concat([j, t.rename("t")], axis=1, join="inner").dropna()
        out["median_err_repro"] = float(er.median()) if len(er) else None
        out["median_err_paper_all"] = float(ep_all.median()) if len(ep_all) else None
        out["median_err_paper_common"] = float(np.median(ps.est_error(jj["p"], jj["t"]))) if len(jj) else None
    return out


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        if x != 0 and (abs(x) >= 1e5 or abs(x) < 1e-3):
            return f"{x:.3g}"
        return f"{x:.{nd}f}"
    return str(x)


def info_buckets(info: Path) -> dict | None:
    """Bucket medians from the fig5_summary of an evaluation_run_info.json (same format as eval_buckets)."""
    if not info.exists():
        return None
    try:
        rep = (ps.load_json(info).get("fig5_summary") or {}).get("reproduced") or {}
    except (OSError, ValueError, AttributeError):
        return None
    norm = {re.sub(r"[^0-9a-z<>.,()\[\]]", "", lab.replace("\u2264", "<=")): lab for _, _, lab in ps.FIG5_BUCKETS}
    out = {}
    for m in ("corrbound_d", "lpbound", "postgres"):
        b = (rep.get(m) or {}).get("buckets") or {}
        row = {}
        for k, v in b.items():
            lab = norm.get(re.sub(r"[^0-9a-z<>.,()\[\]]", "", k))
            if lab:
                row[lab] = (v.get("median_rel"), v.get("n", 0))
        if row:
            out[m] = row
    return out or None


def eval_buckets(dirp: Path) -> dict | None:
    f = {m: dirp / f"{m}_evaluation_time.csv" for m in ("truecardinality", "corrbound_d", "lpbound", "postgres")}
    if not f["truecardinality"].exists():
        return None
    t = pd.read_csv(f["truecardinality"]).set_index("QueryID")["Runtime"]
    out = {}
    for m in ("corrbound_d", "lpbound", "postgres"):
        if not f[m].exists():
            continue
        s = pd.read_csv(f[m]).set_index("QueryID")["Runtime"]
        r = (s / t).dropna()
        row = {}
        for lo, hi, lab in ps.FIG5_BUCKETS:
            q = t.index[(t > lo) & (t <= hi)] if lo > 0 else t.index[t <= hi]
            v = r[r.index.isin(q)]
            row[lab] = (float(v.median()) if len(v) else None, int(len(v)))
        out[m] = row
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(ps.REPRO_DIR_DEFAULT), help="reproduced results (default: results/reproduced)")
    ap.add_argument("--paper-dir", default=str(ps.PAPER_DIR_DEFAULT),
                    help="reference results (default: results/paper; e.g. results/authors_run_2026-09-24 to diff against "
                         "the authors' snapshot)")
    ap.add_argument("--out", default=None, help="markdown output (default: <results-dir>/COMPARISON.md, or "
                    "<results-dir>/COMPARISON_vs_<name of --paper-dir>.md with another --paper-dir)")
    ap.add_argument("--quick", action="store_true", help="accepted for CLI uniformity (compares whatever exists)")
    args = ap.parse_args(argv)
    rdir, pdir = Path(args.results_dir).resolve(), Path(args.paper_dir).resolve()
    vs_paper = pdir == ps.PAPER_DIR_DEFAULT.resolve()
    out_md = Path(args.out) if args.out else rdir / ("COMPARISON.md" if vs_paper else f"COMPARISON_vs_{pdir.name}.md")
    pn = ps.paper_numbers(pdir) or ps.paper_numbers(ps.PAPER_DIR_DEFAULT)
    run_warning = os.environ.get("CORRBOUND_RUN_WARNING", "").strip()  # set by reproduce.sh after failed steps
    md = ["# Reproduced vs paper results" if vs_paper else f"# Reproduced vs `{ps.rel(pdir)}`", "",
          f"Generated by `scripts/compare_with_paper.py` on {_dt.datetime.now().isoformat(timespec='seconds')} "
          f"(load average {ps.load_avg()}).", f"Reproduced: `{ps.rel(rdir)}`, "
          + ("paper" if vs_paper else "reference (in the 'paper' columns below; true cardinalities from results/paper)")
          + f": `{ps.rel(pdir)}`.", ""]
    if run_warning:
        md += [f"**WARNING:** {run_warning}", ""]
    md += ["Estimation error = max(1, est) / max(1, true). `max|dlog2|` = max over common queries of "
           "|log2 max(1, est_repro) - log2 max(1, est_paper)|; `>1%` = #queries whose estimates differ by more than 1 %.", ""]
    files = sorted(p for p in rdir.rglob("*") if p.is_file() and p.name != out_md.name and not p.name.startswith("COMPARISON")
                   and p.relative_to(rdir).parts[0] != "logs") if rdir.exists() else []  # logs/: shipped step logs
    compared = set()

    # --- accuracy CSVs -----------------------------------------------------
    acc_rows = []
    for f in files:
        rel = str(f.relative_to(rdir))
        if f.suffix != ".csv" or not re.match(r"(accuracy_acyclic|accuracy_cyclic|sketch_prefiltered)/", rel):
            continue
        if "/subqueries/" in rel:  # per-subquery estimates: input of the Postgres run, not of a figure or table
            continue
        if "truecardinality" in f.name:
            continue
        targets = [pdir / rel]
        m = re.match(r"accuracy_cyclic/([a-z]+_?[a-z]?)_([a-z]+)_dblp\.csv$", rel)
        if not targets[0].exists() and m:  # solver variants, e.g. lpbound_glop_dblp.csv -> lpbound_dblp.csv
            targets = [pdir / f"accuracy_cyclic/{m.group(1)}_dblp.csv"]
        tp = truth_for(rel, pdir)
        for pp in targets:
            if not pp.exists():
                continue
            try:
                c = compare_estimates(f, pp, tp)
            except Exception as e:  # noqa: BLE001
                c = {"error": f"{type(e).__name__}: {e}"}
            acc_rows.append((rel, ps.rel(pp), c))
            compared.add(f)
    partial = sorted({rel for rel, _, c in acc_rows if "error" not in c and c.get("n_repro", 0) < c.get("n_paper", 0)})
    if partial:
        md += [f"**Partial run:** {len(partial)} reproduced file(s) cover only a subset of the queries (column n), e.g. "
               f"`{partial[0]}`. A reproduction check is `>1%` = 0 and a tiny `max|dlog2|` on the common queries; "
               "medians and timings over a subset (e.g. `--quick`: 3-10 queries) cover only those queries; the paper's "
               "numbers cover the full workload.", ""]
    md += ["## Estimates", "", "| reproduced file | paper file | n (repro/paper/common) | median err repro | median err paper (common / all) | max\\|dlog2\\| | >1% |",
           "|---|---|---|---|---|---|---|"]
    for rel, pp, c in acc_rows:
        if "error" in c:
            md.append(f"| {rel} | {pp} | error: {c['error']} | | | | |")
            continue
        md.append(f"| {rel} | {pp.replace('results/paper/', '')} | {c['n_repro']}/{c['n_paper']}/{c['n_common']} | {fmt(c.get('median_err_repro'))} | "
                  f"{fmt(c.get('median_err_paper_common'))} / {fmt(c.get('median_err_paper_all'))} | {fmt(c.get('max_abs_log2_diff'), 4)} | {c.get('n_diff_gt_1pct', '-')} |")
    if not acc_rows:
        md.append("| (no reproduced estimate files yet) | | | | | | |")
    md.append("")

    # --- GIP timing JSONs ----------------------------------------------------
    t1 = pn.get("table1_estimation_time_ms", {})
    sweep = {str(r["R"]): r["gip_ms"] for r in pn.get("fig4_joblight_rank_sweep", [])}

    def pdf_gip(name: str):
        m = re.match(r"gip_time_corrbound_d_(joblight|stats)_R(\d+)\.json", name)
        if m:
            b, R = m.groups()
            if b == "joblight" and R in sweep:
                return sweep[R]
            if int(R) == ps.FIG1_R[b]:
                return ps.deep_get(t1, "corrbound_d", b, "gip")
            if int(R) == ps.R_EXACT:
                return ps.deep_get(t1, "corrbound_e", b, "gip")
        m = re.match(r"gip_time_corrbound_s_(joblight|stats)_r5_c(\d+)\.json", name)
        if m and int(m.group(2)) == ps.SKETCH_COLS[m.group(1)]:
            return ps.deep_get(t1, "corrbound_s", m.group(1), "gip")
        return None

    md += ["## GIP timing (mean ms per query)", "",
           "paper = the number printed in the paper (Table 1, Fig 4 labels); for ranks without a printed number, the "
           "mean of the paper's result file." if vs_paper else f"reference = the same file in `{ps.rel(pdir)}`.", "",
           "| file | reproduced | " + ("paper" if vs_paper else "reference") + " | method | load avg |", "|---|---|---|---|---|"]
    n_gip = 0
    for f in files:
        rel = str(f.relative_to(rdir))
        if not f.name.startswith("gip_time_") or f.suffix != ".json":
            continue
        pp = pdir / rel
        try:
            d = ps.load_json(f)
            la = d.get("load_avg") or d.get("load_avg_start") if isinstance(d, dict) else None
            ref = pdf_gip(f.name) if vs_paper else None
            if ref is None and pp.exists():
                ref = ps.gip_mean_ms(pp)
            impl = d.get("implementation", "") if isinstance(d, dict) else ""
            method = ("native C kernels" if impl.startswith("native") else "NumPy kernel" if impl.startswith("NumPy")
                      else "Python" if impl else "Python (first call)")
            if isinstance(d, dict) and d.get("threads"):
                method += f", {d['threads']} thread{'s' if d['threads'] != 1 else ''}"
            if isinstance(d, dict) and d.get("n_best"):
                method += f", best of {d['n_best']}"
            md.append(f"| {rel} | {fmt(ps.gip_mean_ms(f))} | {fmt(ref)} | {method} | {la if la is not None else '-'} |")
        except Exception as e:  # noqa: BLE001
            md.append(f"| {rel} | error {type(e).__name__}: {e} | | | |")
        compared.add(f)
        n_gip += 1
    if not n_gip:
        md.append("| (none yet) | | | | |")
    md.append("")

    # --- Tables 1 / 2 -------------------------------------------------------
    res = ps.Resolver("reproduced", rdir, pdir)
    t1d = mt.collect_table1(res, pn)
    t2d = mt.collect_table2(res, pn)
    if not vs_paper:  # the table cells and their marks are defined against results/paper and the PDF
        md += ["## Tables 1 and 2", "",
               f"Not compared with `{ps.rel(pdir)}` here: the timings differ from run to run, and the table marks "
               "(`*`, `†`, `§`) refer to results/paper and the paper PDF. `COMPARISON.md` (the same script without "
               "--paper-dir) compares Tables 1 and 2 with the paper.", ""]
    else:
        md += ["## Table 1 (estimation time, ms): this run (paper)", "",
               "Marks: `*` = value from results/paper (no file in the reproduced tree); `†` = value as printed in the paper. "
               "Competitor rows are always the paper's numbers.", "", "| estimator | JOBlight | STATS |", "|---|---|---|"]
        for est in mt.T1_ROWS:
            md.append(f"| {ps.LABELS[est]} | " + " | ".join(
                f"{mt.t1_cell(t1d['cells'][est][b], False)} ({mt.t1_paper_cell(t1d['paper'][est][b])})" for b in mt.BENCHES) + " |")
        md += ["", "## Table 2 (precompute s / space MB): this run (paper)", "", "| estimator | JOBlight | STATS | SM |", "|---|---|---|---|"]
        for est in mt.T2_ROWS:
            cells = []
            for b in ("joblight", "stats", "sm"):
                t, s = t2d["cells"][est][b]
                pv = t2d["paper"][est][b]
                cells.append(f"{t.text()} / {s.text()} ({' / '.join(mt.fmt_num(x, None) for x in pv) if pv else '-'})")
            md.append(f"| {ps.LABELS[est]} | " + " | ".join(cells) + " |")
        for n in t2d.get("notes", []):
            md.append(f"\n{n}")
        md.append("")
    for f in files:
        if re.search(r"(precompute/|estimation_time/.*summary_)", str(f.relative_to(rdir))):
            compared.add(f)

    # --- Postgres evaluation --------------------------------------------------
    ev_r = eval_buckets(rdir / "evaluation_time/joblight")
    ev_note = ""
    if not ev_r:  # per-query files absent (e.g. the authors' snapshot): the bucket summary of evaluation_run_info.json
        ev_r = info_buckets(rdir / "evaluation_time/joblight/evaluation_run_info.json")
        if ev_r:
            ev_note = (" The per-query `*_evaluation_time.csv` files are not in this directory: the medians are the "
                       "`fig5_summary` of `evaluation_time/joblight/evaluation_run_info.json`, written by that run.")
    if ev_r:
        ev_p = eval_buckets(pdir / "evaluation_time/joblight") if not vs_paper else None
        if ev_p:
            ref_lab, ref_note = f"`{ps.rel(pdir)}`", f"Reference: the per-query files in `{ps.rel(pdir)}/evaluation_time/joblight/`."
        else:
            ev_p = eval_buckets(ps.PAPER_DIR_DEFAULT / "evaluation_time/joblight") or {}
            ref_lab, ref_note = "paper files", "Reference: the TrueCard, LpBound and Postgres files of `results/paper/evaluation_time/joblight/` (PostgreSQL 13.14)."
        md += [f"## Postgres evaluation (median time relative to TrueCard per TrueCard-runtime bucket): this run ({ref_lab})", "",
               ref_note + ev_note, "",
               "| method | " + " | ".join(l for _, _, l in ps.FIG5_BUCKETS) + " |", "|---" * (1 + len(ps.FIG5_BUCKETS)) + "|"]
        for m, row in ev_r.items():
            prow = ev_p.get(m, {})
            md.append(f"| {ps.LABELS[m]} | " + " | ".join(
                f"{fmt(row[l][0], 2)} n={row[l][1]} ({fmt(prow.get(l, (None, 0))[0], 2)})" for _, _, l in ps.FIG5_BUCKETS) + " |")
        md.append("")
        for f in files:
            if "evaluation_time/" in str(f):
                compared.add(f)
    t3 = mt.collect_table3(ps.Resolver("reproduced", rdir, pdir))
    if t3["origin"] == "measured":
        md += ["## Table 3 (JOBlight-Q68): this run vs paper", "", "| estimator | parallel | join order | operators | time s (paper) | paper plan |", "|---|---|---|---|---|---|"]
        pidx = {(r["estimator"], r["parallel"]): r for r in t3["paper"]}
        for r in t3["rows"]:
            pr = pidx.get((r["estimator"], r["parallel"]), {})
            md.append(f"| {r['estimator']} | {r['parallel']} | {r['join_order']} | {r['join_operators']} | {fmt(r['time_s'])} ({fmt(pr.get('time_s'))}) | "
                      f"{pr.get('join_order', '-')}: {pr.get('join_operators', '-')} |")
        md.append("")

    # --- optimized path summaries ----------------------------------------------
    opt = sorted(rdir.glob("estimation_time_optimized/*/summary*.json")) if rdir.exists() else []
    if opt:
        md += ["## Optimized native path (summary files, see docs/OPTIMIZED_PIPELINE.md)", ""]
        for f in opt:
            d = ps.load_json(f)
            flat = {k: v for k, v in (d.items() if isinstance(d, dict) else []) if isinstance(v, (int, float, str)) and not isinstance(v, bool)}
            md.append(f"- `{ps.rel(f)}`: " + ", ".join(f"{k}={fmt(v) if isinstance(v, float) else v}" for k, v in list(flat.items())[:14]))
            for sec, sv in (d.items() if isinstance(d, dict) else []):
                means = {k: v["mean"] for k, v in sv.items() if isinstance(v, dict) and isinstance(v.get("mean"), (int, float))} if isinstance(sv, dict) else {}
                if means:
                    label = {"paper_path_measured": "Python implementation wall time including Python overhead"}.get(sec, sec)
                    md.append(f"  - {label} (mean ms): " + ", ".join(f"{k}={fmt(float(v))}" for k, v in means.items()))
            compared.add(f)
        md.append("")

    rest = [str(f.relative_to(rdir)) for f in files if f not in compared]
    md += ["## Other reproduced files (raw data behind the summaries above, or not compared)", ""] + ([f"- `{r}`" for r in rest] if rest else ["- none"]) + [""]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md))

    # compact console output
    print(f"compare_with_paper: {len(files)} reproduced files under {ps.rel(rdir)}")
    for rel, pp, c in acc_rows:
        if "error" in c:
            print(f"  {rel}: {c['error']}")
            continue
        print(f"  {rel} vs {pp.replace('results/paper/', '')}: n={c['n_common']}/{c['n_paper']} medErr {fmt(c.get('median_err_repro'))} "
              f"(paper {fmt(c.get('median_err_paper_common'))}) max|dlog2|={fmt(c.get('max_abs_log2_diff'), 4)} >1%={c.get('n_diff_gt_1pct', '-')}")
    for line in md:
        if line.startswith("| gip_time") or line.startswith("| accuracy_acyclic/") and "gip_time" in line:
            print("  " + line)
    print("  Table 1 (this run (paper)):")
    for est in ("lpbound", "corrbound_d", "corrbound_s", "corrbound_e"):
        print(f"    {ps.LABELS[est]:<12s} " + "  ".join(f"{b}: {mt.t1_cell(t1d['cells'][est][b], False)} ({mt.t1_paper_cell(t1d['paper'][est][b])})" for b in mt.BENCHES))
    print("  Table 2 (this run (paper)):")
    for est in ("lpbound", "corrbound_d", "corrbound_s", "corrbound_e"):
        cells = []
        for b in ("joblight", "stats", "sm"):
            t, s = t2d["cells"][est][b]
            pv = t2d["paper"][est][b]
            cells.append(f"{b}: {t.text()}/{s.text()} ({'/'.join(mt.fmt_num(x, None) for x in pv) if pv else '-'})")
        print(f"    {ps.LABELS[est]:<12s} " + "  ".join(cells))
    if rest:
        print(f"  not compared: {len(rest)} files (listed in the markdown)")
    print(f"wrote {ps.rel(out_md)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
