#!/usr/bin/env python3
"""Build the paper's figures (Fig 1-5) from results/paper or results/reproduced.

    python scripts/make_figures.py --source paper          # figures from the shipped paper results
    python scripts/make_figures.py --source reproduced     # figures from results/reproduced (+ per-file fallback)
    python scripts/make_figures.py --source reproduced --figures 1,4

Outputs (PDF + PNG):
    --source reproduced : <out>/fig1_accuracy_acyclic.pdf ... <out>/fig5_postgres_evaluation.pdf
    --source paper      : <out>/paper/fig1_accuracy_acyclic.pdf ...
    provenance          : <out>/provenance_<source>.json (+ one printed line per input)

Provenance rule: with --source reproduced, the inputs of OUR estimators (LpBound,
CorrBound-d/-s/-e) are read from --results-dir; any file missing there falls back to
results/paper (origin 'paper-fallback'). Competitors (SafeBound, UCISketch, Postgres, DBX,
DuckDB, FactorJoin, BayesCard, DeepDB) and true cardinalities always come from results/paper.
Fig 5 never mixes sources (all four evaluation-time files must come from the same run).

Marking (--source reproduced): boxes drawn from a results/paper fallback file are grey and
hatched '//', 'n=' marks a reproduced series with fewer queries than the workload (e.g. --quick),
and a red note under the figure names the results dir and the fallback. A figure without ANY
reproduced input is not drawn (use --source paper for the paper's version).

Estimation error = max(1, estimate) / max(1, true cardinality) (paper Sec. 7.1).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

ps.set_env()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import pandas as pd  # noqa: E402

FIG_NAMES = {
    1: "fig1_accuracy_acyclic",
    2: "fig2_accuracy_cyclic",
    3: "fig3_sketch_prefiltered",
    4: "fig4_rank_sweep",
    5: "fig5_postgres_evaluation",
}
BL = ps.BENCH_LABEL


class Skip(Exception):
    """Raised when a figure cannot be built from the available inputs."""


def _save(fig, out_dir: Path, name: str, formats: list[str], extra=None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", bbox_extra_artists=extra, dpi=200 if ext == "png" else None)
        written.append(ps.rel(p))
    plt.close(fig)
    return written


def _truth(res: ps.Resolver, item: str, bench: str) -> pd.Series:
    p, o = res.find(f"accuracy_acyclic/{bench}/truecardinality_{bench}.csv", competitor=True)
    if p is None:
        raise Skip(f"true cardinalities for {bench} not found in {ps.rel(res.paper_dir)}")
    t = ps.load_estimates(p)
    res.record(item, f"{BL[bench]} TrueCard", p, o, n=len(t))
    return t


def _box_style(bp, face, hatch="", lw=0.6):
    for patch in bp["boxes"]:
        patch.set_facecolor(face)
        patch.set_edgecolor("black")
        patch.set_hatch(hatch)
        patch.set_linewidth(lw)
    for k in ("whiskers", "caps"):
        for line in bp[k]:
            line.set_linewidth(lw)


FALLBACK_FACE, FALLBACK_HATCH = "#d0d0d0", "//"


def _origin(res: ps.Resolver, item: str, what: str) -> str | None:
    """Origin recorded for one input of a figure (reproduced | paper | paper-fallback | missing)."""
    for r in reversed(res.records):
        if r["item"] == item and r["what"] == what:
            return r["origin"]
    return None


def _style_origin(bp, origin: str | None) -> None:
    """Grey + '//' for a box drawn from a results/paper fallback file."""
    if origin == "paper-fallback":
        for patch in bp["boxes"]:
            patch.set_facecolor(FALLBACK_FACE)
            patch.set_hatch(FALLBACK_HATCH)
            patch.set_edgecolor("#707070")


def _require_reproduced(res: ps.Resolver, item: str) -> None:
    """--source reproduced: a figure whose inputs of OUR estimators are all fallbacks is not drawn."""
    if res.source != "reproduced":
        return
    ours = [r for r in res.records if r["item"] == item and r["origin"] in ("reproduced", "paper-fallback")]
    if ours and not any(r["origin"] == "reproduced" for r in ours):
        raise Skip(f"no reproduced input in {ps.rel(res.repro_dir)} (every input would be a results/paper fallback); "
                   f"run the experiment first (README, section 3)")


FEW_POINTS = 20  # Fig 1: a partial series with at most this many queries is also drawn point by point


def _banner(fig, ax, res: ps.Resolver, item: str, extra: list | None = None):
    """Red note under the axes: which results dir, and which series are results/paper fallbacks."""
    if res.source != "reproduced":
        return None
    fb = [r["what"] for r in res.records if r["item"] == item and r["origin"] == "paper-fallback"]
    partial = [r for r in res.records if r["item"] == item and r["origin"] == "reproduced"
               and r.get("n_expected") and r.get("n") is not None and r["n"] < r["n_expected"]]
    default = res.repro_dir == ps.REPRO_DIR_DEFAULT.resolve()
    if default and not fb and not partial:
        return None
    quick = res.repro_dir.name == "quick"
    few = item == "fig1" and any(r["n"] <= FEW_POINTS for r in partial)
    lines = [f"Reproduced inputs: {ps.rel(res.repro_dir)}"
             + (" (--quick smoke test, not the paper's numbers)" if quick else "")
             + (" (partial run: n = #queries of a series with fewer than all queries)" if partial else "")]
    if few:
        lines.append(f"Red diamonds: the individual queries of a series with n <= {FEW_POINTS}")
    if fb:
        lines.append("Grey, hatched // = results/paper fallback (not re-run here): " + ", ".join(sorted(set(fb)))[:230])
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    t = fig.text(bb.x0, bb.y0 - 0.01, "\n".join(lines), ha="left", va="top", fontsize=6.5, color="#b00000", wrap=False)
    return t


# ----------------------------------------------------------------------------
# Fig 1: acyclic accuracy, JOBlight + STATS
# ----------------------------------------------------------------------------


def fig1_candidates(m: str, b: str) -> list[str]:
    d = f"accuracy_acyclic/{b}"
    if m == "lpbound":
        return [f"{d}/lpbound_{b}.csv"]
    if m == "corrbound_d":
        return [f"{d}/corrbound_d_{b}_R{ps.FIG1_R[b]}.csv"]
    if m == "corrbound_s":
        return [f"{d}/corrbound_s_{b}_r5_c{ps.SKETCH_COLS[b]}.csv"]
    if m == "corrbound_e":
        return [f"{d}/corrbound_e_{b}.csv", f"{d}/corrbound_d_{b}_R{ps.R_EXACT}.csv"]
    if m == "ucisketch":
        return [f"{d}/ucisketch_{b}_r5_c100000.csv"]
    return [f"{d}/{m}_{b}.csv"]


def load_fig1_data(res: ps.Resolver, item: str = "fig1") -> dict[str, list[tuple[str, pd.Series]]]:
    data: dict[str, list[tuple[str, pd.Series]]] = {}
    for b in ("joblight", "stats"):
        truth = _truth(res, item, b)
        data[b] = []
        for m in ps.FIG1_ORDER:
            p, o = res.find(*fig1_candidates(m, b), competitor=m not in ps.OURS)
            if p is None:
                if b == "stats" and m in ("bayescard", "deepdb"):
                    continue  # not supported on STATS (paper caption)
                res.record(item, f"{BL[b]} {ps.LABELS[m]}", None, "missing", note="not plotted")
                continue
            err = ps.errors_vs_truth(ps.load_estimates(p), truth)
            if err.empty:
                res.record(item, f"{BL[b]} {ps.LABELS[m]}", p, o, n=0, n_expected=ps.N_QUERIES[b], note="no rows, not plotted")
                continue
            note = "negative estimates -> 1" if m == "ucisketch" else None
            res.record(item, f"{BL[b]} {ps.LABELS[m]}", p, o, n=len(err), n_expected=ps.N_QUERIES[b], note=note)
            data[b].append((m, err))
    return data


def fig1(res: ps.Resolver, out_dir: Path, formats: list[str]) -> list[str]:
    data = load_fig1_data(res)
    _require_reproduced(res, "fig1")
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    pos = 0
    bench_spans = []
    for b in ("joblight", "stats"):
        start = pos
        present = dict(data[b])
        for g, ms in ps.FIG1_GROUPS:
            ms = [m for m in ms if m in present]
            if not ms:
                continue
            ax.axvspan(pos - 0.5, pos + len(ms) - 0.5, color=ps.GROUP_BG[g], alpha=0.55, zorder=0, lw=0)
            for m in ms:
                bp = ax.boxplot(
                    [present[m].values],
                    positions=[pos],
                    widths=0.72,
                    patch_artist=True,
                    flierprops=dict(marker="o", markersize=2.2, markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.5),
                    medianprops=dict(color="#e8590c", linewidth=1.0),
                    zorder=3,
                )
                _box_style(bp, ps.FIG1_COLOR[m], ps.GROUP_HATCH[g])
                _style_origin(bp, _origin(res, "fig1", f"{BL[b]} {ps.LABELS[m]}"))
                if len(present[m]) < ps.N_QUERIES[b]:  # partial reproduced file (e.g. --quick): say so in the plot
                    ax.text(pos, 0.985, f"n={len(present[m])}", transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
                            ha="center", va="top", fontsize=6, color="#b00000", rotation=90, zorder=7)
                    if len(present[m]) <= FEW_POINTS:  # a box of a few queries can collapse to a dot: draw the points
                        k = len(present[m])
                        xs = [pos + (0.36 * (j / (k - 1) - 0.5) if k > 1 else 0.0) for j in range(k)]
                        ax.scatter(xs, present[m].values, s=9, marker="D", facecolor="#b00000", edgecolor="black",
                                   linewidths=0.3, zorder=8)
                pos += 1
        bench_spans.append((b, start, pos - 1))
    for _, _, end in bench_spans[:-1]:
        ax.axvline(end + 0.5, color="gray", linestyle="--", linewidth=1.2, zorder=4)
    ax.axhline(1, color="red", linestyle="--", linewidth=1.2, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1e7)
    ax.set_yticks([10.0**k for k in range(-4, 8)])
    ax.yaxis.grid(True, which="major", color="#bbbbbb", linewidth=0.5, zorder=1)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.5, pos - 0.5)
    ax.set_xticks([(s + e) / 2 for _, s, e in bench_spans])
    ax.set_xticklabels([f"{BL[b]}\n({ps.N_QUERIES[b]} queries)" for b, _, _ in bench_spans], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Estimation Error")
    # one legend per group, above the axes (as in the paper, but outside the data area)
    present_all = {m for b in data for m, _ in data[b]}
    groups = [(g, [m for m in ms if m in present_all]) for g, ms in ps.FIG1_GROUPS]
    groups = [(g, ms) for g, ms in groups if ms]
    def make_legends(loc: str, y: float) -> list:
        out = []
        for i, (g, ms) in enumerate(groups):
            handles = [mpatches.Rectangle((0, 0), 1, 1, facecolor=ps.FIG1_COLOR[m], edgecolor="black", hatch=ps.GROUP_HATCH[g], lw=0.6)
                       for m in ms]
            labels = [ps.LABELS[m] + (" (5x100k)" if m == "ucisketch" else "") for m in ms]
            leg = ax.legend(
                handles, labels, title=g, loc=loc, bbox_to_anchor=((i + 0.5) / len(groups), y),
                frameon=True, edgecolor="black", fancybox=False, handlelength=1.6, handleheight=1.0, borderpad=0.35,
                labelspacing=0.25, handletextpad=0.4,
            )
            leg.get_title().set_fontweight("bold")
            leg.get_frame().set_facecolor(ps.lighten(ps.GROUP_BG[g], 0.6))
            leg.get_frame().set_linewidth(0.6)
            ax.add_artist(leg)
            out.append(leg)
        return out

    # place once to measure, then top-align all group legends above the axes (as in the paper)
    legends = make_legends("lower center", 1.02)
    fig.canvas.draw()
    inv = ax.transAxes.inverted()
    hmax = max(inv.transform(l.get_window_extent())[1, 1] - inv.transform(l.get_window_extent())[0, 1] for l in legends)
    for l in legends:
        l.remove()
    legends = make_legends("upper center", 1.02 + hmax)
    b = _banner(fig, ax, res, "fig1")
    return _save(fig, out_dir, FIG_NAMES[1], formats, extra=legends + ([b] if b else []))


# ----------------------------------------------------------------------------
# Fig 2: cyclic SM queries grouped by #edge relations
# ----------------------------------------------------------------------------


def count_edge_relations(sql_path: Path) -> int | None:
    """Notebook accuracy_cyclic.py: max edge alias index + 1 from the FROM line."""
    for line in sql_path.read_text().splitlines():
        if line.startswith("FROM"):
            parts = [e.strip() for e in line.replace("FROM", "").strip().split(",")]
            edges = [int(e.split(" ")[1].replace("e", "")) for e in parts if "edge" in e]
            return max(edges) + 1 if edges else None
    return None


def sm_edges() -> pd.Series:
    d = ps.REPO / "benchmarks" / "workloads" / "subgraph_matching" / "dblp"
    files = sorted(f for f in d.glob("*.sql") if "_8_" in f.name)
    return pd.Series({f.stem: count_edge_relations(f) for f in files}, name="edges")


def load_fig2_data(res: ps.Resolver, item: str = "fig2"):
    p, o = res.find("accuracy_cyclic/truecardinality_dblp.csv", competitor=True)
    if p is None:
        raise Skip("accuracy_cyclic/truecardinality_dblp.csv not found")
    truth = ps.load_estimates(p)
    res.record(item, "SM TrueCard", p, o, n=len(truth))
    data = {}
    for m in ps.FIG2_ESTIMATORS:
        p, o = res.find(f"accuracy_cyclic/{m}_dblp.csv", competitor=m not in ps.OURS)
        if p is None:
            res.record(item, f"SM {ps.LABELS[m]}", None, "missing", note="not plotted")
            continue
        err = ps.errors_vs_truth(ps.load_estimates(p), truth)
        res.record(item, f"SM {ps.LABELS[m]}", p, o, n=len(err), n_expected=ps.N_QUERIES["dblp"])
        data[m] = err
    return truth, data


def fig2(res: ps.Resolver, out_dir: Path, formats: list[str]) -> list[str]:
    truth, data = load_fig2_data(res)
    _require_reproduced(res, "fig2")
    edges = sm_edges()
    groups = sorted(int(x) for x in edges.dropna().unique())
    counts = edges[edges.index.isin(truth.index)].value_counts()
    ests = [m for m in ps.FIG2_ESTIMATORS if m in data]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i in range(len(groups)):
        if i % 2 == 1:
            ax.axvspan(i - 0.5, i + 0.5, color="#EBEBEB", zorder=0, lw=0)
    spacing, width = 0.2, 0.35
    offset = (len(ps.FIG2_ESTIMATORS) - 1) * spacing / 2
    for i, g in enumerate(groups):
        qs = edges.index[edges == g]
        for j, m in enumerate(ps.FIG2_ESTIMATORS):
            if m not in data:
                continue
            vals = data[m][data[m].index.isin(qs)].values
            if len(vals) == 0:
                continue
            x = i + j * spacing - offset
            bp = ax.boxplot([vals], positions=[x], widths=width, patch_artist=True, showfliers=False,
                            medianprops={"color": "black", "linewidth": 0.8}, zorder=3)
            _box_style(bp, ps.FIG2_COLOR[m], ps.FIG2_HATCH[m], lw=0.5)
            _style_origin(bp, _origin(res, "fig2", f"SM {ps.LABELS[m]}"))
            if len(data[m]) < ps.N_QUERIES["dblp"]:  # partial reproduced file (e.g. --quick): n per box
                ax.text(x, 0.985, f"n={len(vals)}", transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
                        ha="center", va="top", fontsize=5, color="#b00000", rotation=90, zorder=7)
    ax.set_yscale("log")
    ax.axhline(1, color="r", linestyle="--", linewidth=1.3, zorder=4)
    ax.set_yticks(sorted([10.0**k for k in range(-8, 13, 2)] + [10.0]))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlim(-0.62, len(groups) - 0.38)
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ours = [m for m in data if m in ps.OURS and _origin(res, "fig2", f"SM {ps.LABELS[m]}") == "reproduced"]
    partial = any(len(data[m]) < ps.N_QUERIES["dblp"] for m in ours)
    ran = set().union(*(set(data[m].index) for m in ours)) if ours else set()
    for i, g in enumerate(groups):
        n_all = int(counts.get(g, 0))
        if partial:  # e.g. --quick: how many queries of the group this run reproduced ("not run": none)
            n_ran = int(edges.index[(edges == g)].isin(list(ran)).sum())
            txt = f"{n_ran}/{n_all} run" if n_ran else "not run"
        else:
            txt = f"{n_all} queries"
        ax.text(i, -0.075 - (0.05 if i % 2 else 0.0), txt, transform=trans, ha="center", va="top", fontsize=6,
                **({"color": "#b00000"} if partial else {}))
    if partial:
        ax.set_xlabel("Number of edge relations in query (red: reproduced queries / all queries of the group)",
                      labelpad=22, fontsize=8)
    else:
        ax.set_xlabel("Number of edge relations in query", labelpad=22)
    ax.set_ylabel("Estimation Error")
    ax.yaxis.grid(True, linestyle="--", which="major", color="#d3d3d3")
    ax.set_axisbelow(True)
    handles = [mpatches.Rectangle((0, 0), 1, 1, facecolor=ps.FIG2_COLOR[e], edgecolor="black", linewidth=0.5, hatch=ps.FIG2_HATCH[e],
                                  label=ps.LABELS[e]) for e in ests]
    if any(len(data[m]) < ps.N_QUERIES["dblp"] for m in data):  # keep the n= marks at the top readable
        leg = ax.legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    else:
        leg = ax.legend(handles=handles, fontsize=8, loc="upper left")
    b = _banner(fig, ax, res, "fig2")
    return _save(fig, out_dir, FIG_NAMES[2], formats, extra=[leg, b] if b else None)


# ----------------------------------------------------------------------------
# Fig 3: STATS pre-filtered sketches, grouped by #relations
# ----------------------------------------------------------------------------


def relation_counts(bench: str) -> pd.Series:
    df = pd.read_csv(ps.REPO / "benchmarks" / "workloads" / bench / f"{bench}_relation_counts.csv")
    return pd.Series(df["Relations"].values, index=df["QueryID"].values, name="num_relations")


def load_fig3_data(res: ps.Resolver, item: str = "fig3"):
    truth = _truth(res, item, "stats")
    data = []
    for m, bins, label, color in ps.FIG3_SERIES:
        p, o = res.find(f"sketch_prefiltered/stats/{m}_stats_r5_c{bins}.csv", competitor=m not in ps.OURS)
        if p is None:
            res.record(item, label, None, "missing", note="not plotted")
            continue
        err = ps.errors_vs_truth(ps.load_estimates(p), truth)
        res.record(item, label, p, o, n=len(err), n_expected=ps.N_QUERIES["stats"],
                   note="negative estimates -> 1" if m == "ucisketch" else None)
        data.append((label, color, err))
    return data


def fig3(res: ps.Resolver, out_dir: Path, formats: list[str]) -> list[str]:
    data = load_fig3_data(res)
    if not data:
        raise Skip("no Fig 3 inputs")
    _require_reproduced(res, "fig3")
    nrel = relation_counts("stats")
    groups = sorted(nrel.unique())
    k = len(data)
    width = 0.8 / k
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for i, g in enumerate(groups):
        qs = nrel.index[nrel == g]
        for j, (label, color, err) in enumerate(data):
            vals = err[err.index.isin(qs)].values
            if len(vals) == 0:
                continue
            bp = ax.boxplot([vals], positions=[i - 0.4 + width * (j + 0.5)], widths=width * 0.9, patch_artist=True,
                            flierprops=dict(marker="d", markersize=2.2, markerfacecolor="#444444", markeredgecolor="#444444"),
                            medianprops=dict(color="#333333", linewidth=0.8), zorder=3)
            _box_style(bp, color, "", lw=0.5)
            _style_origin(bp, _origin(res, "fig3", label))
    for i in range(len(groups) - 1):
        ax.axvline(i + 0.5, color="grey", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.axhline(1, color="red", linestyle="--", linewidth=1.3, zorder=4)
    ax.set_xticks(range(len(groups)))
    counts = nrel.value_counts()
    ax.set_xticklabels([f"{g}\n({counts[g]} Queries)" for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_xlabel("Number of Relations")
    ax.set_ylabel("Estimation Error")
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    handles = [mpatches.Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l) for l, c, _ in data]
    ax.legend(handles=handles, loc="lower left", fontsize=7)
    b = _banner(fig, ax, res, "fig3")
    return _save(fig, out_dir, FIG_NAMES[3], formats, extra=[b] if b else None)


# ----------------------------------------------------------------------------
# Fig 4: JOBlight CorrBound-d rank sweep
# ----------------------------------------------------------------------------


def load_fig4_data(res: ps.Resolver, item: str = "fig4"):
    truth = _truth(res, item, "joblight")
    d = "accuracy_acyclic/joblight"
    rows = []
    for R in ps.FIG4_RANKS:
        if res.source == "paper":
            p, o = None, "missing"
        else:
            cands = [f"{d}/corrbound_d_joblight_R{R}.csv"] + ([f"{d}/corrbound_e_joblight.csv"] if R == ps.R_EXACT else [])
            p, o = res.find(*cands, paper_candidates=(f"{d}/corrbound_d_joblight_R{R}.csv",))
        if p is None:
            res.record(item, f"CorrBound-d R={R}", None, "missing", note="not plotted")
            continue
        err = ps.errors_vs_truth(ps.load_estimates(p), truth)
        err = err.clip(lower=1.0)  # errors are floored at 1 for the plot
        if err.empty:
            res.record(item, f"CorrBound-d R={R}", p, o, n=0, n_expected=70, note="no rows, not plotted")
            continue
        res.record(item, f"CorrBound-d R={R}", p, o, n=len(err), n_expected=70, note="errors floored at 1 for the plot")
        gip, go, gp = ps.resolve_value(res, f"{d}/gip_time_corrbound_d_joblight_R{R}.json", ps.gip_mean_ms)
        res.record(item, f"GIP time R={R}", gp, go, note=f"mean_ms={gip:.3f}" if gip is not None else None)
        # space: from a results/paper sizes.json the number printed in the paper; reproduced: k-way + two-way pickle size (MB = 2^20 bytes)
        space, so, sp = ps.resolve_value(res, "precompute/joblight/sizes.json",
                                         lambda f, R=R: ps.corrbound_d_space_mib(ps.load_json(f), R,
                                                                                 prefer_paper=ps.is_under(f, res.paper_dir))[0])
        res.record(item, f"space R={R}", sp, so, note=f"{space:.2f} MiB" if space is not None else None)
        rows.append((R, err, space, gip))
    return rows


def fig4(res: ps.Resolver, out_dir: Path, formats: list[str]) -> list[str]:
    rows = load_fig4_data(res)
    if not rows:
        raise Skip("results/paper has no rank-sweep result files; Fig 4 is drawn from a run of the experiments"
                   if res.source == "paper" else "no Fig 4 inputs")
    _require_reproduced(res, "fig4")
    sweep = {int(r["R"]): r.get("gip_ms") for r in ps.paper_numbers(res.paper_dir).get("fig4_joblight_rank_sweep", [])}
    top = 20.0
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    labels = []
    for i, (R, err, space, gip) in enumerate(rows):
        bp = ax.boxplot([err.values], positions=[i], widths=0.8, patch_artist=True,
                        flierprops=dict(marker="d", markersize=3, markerfacecolor="black", markeredgecolor="black"),
                        medianprops=dict(color="#333333", linewidth=1.0), zorder=3)
        _box_style(bp, ps.FIG4_COLORS[ps.FIG4_RANKS.index(R) % len(ps.FIG4_COLORS)], "", lw=0.7)
        _style_origin(bp, _origin(res, "fig4", f"CorrBound-d R={R}"))
        pct = "100%" if R >= ps.FIG4_FULL_RANK else f"{100.0 * R / ps.FIG4_FULL_RANK:.2f}%"
        sp = f"{round(space, 2)} MB" if space is not None else "n/a MB"
        # a GIP label read from results/paper shows the number printed in the paper's Fig 4
        if _origin(res, "fig4", f"GIP time R={R}") in ("paper", "paper-fallback") and sweep.get(R):
            gip = sweep[R]
        tm = f"{round(gip, 2)} ms" if gip is not None else "n/a ms"
        labels.append(f"{pct}\n{sp}\n{tm}")
        if R == ps.FIG1_R["joblight"]:
            ax.add_patch(mpatches.Rectangle((i - 0.42, 0.1), 0.84, top - 0.1, linewidth=1.6, edgecolor="red", facecolor="none",
                                            zorder=6, clip_on=False))
    ax.axhline(1, color="red", linestyle="--", linewidth=1.2, zorder=5)
    ax.set_ylim(0.1, top)
    ticks = [0, 5, 10, 15, 20]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t}x" for t in ticks])
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_title("JOBlight", fontweight="bold")
    ax.set_ylabel("Estimation Error")
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    extra = []
    b = _banner(fig, ax, res, "fig4")
    if b:
        extra.append(b)
    return _save(fig, out_dir, FIG_NAMES[4], formats, extra=extra or None)


# ----------------------------------------------------------------------------
# Fig 5: Postgres evaluation time relative to TrueCard
# ----------------------------------------------------------------------------


def load_fig5_data(res: ps.Resolver, item: str = "fig5"):
    names = ["truecardinality"] + [m for m, _, _ in ps.FIG5_METHODS]
    rels = {m: f"evaluation_time/joblight/{m}_evaluation_time.csv" for m in names}
    dirs = [res.main_dir] if res.source == "paper" else [res.repro_dir]
    base = None
    for d in dirs:
        if all((d / r).exists() for r in rels.values()):
            base = d
            break
    if base is None:
        d = dirs[0]
        missing = [ps.rel(d / r) for r in rels.values() if not (d / r).exists()]
        raise Skip("Fig 5 needs all four evaluation-time files from ONE Postgres run; missing: " + ", ".join(missing)
                   + ("  (results/paper has no CorrBound-d evaluation times; Fig 5 is drawn from a run of the PostgreSQL "
                      "experiment, docs/POSTGRES.md)" if res.source == "paper" else
                      "  (written by the PostgreSQL step of reproduce.sh, docs/POSTGRES.md)"))
    origin = "paper" if res.source == "paper" else "reproduced"
    info = base / "evaluation_time/joblight/evaluation_run_info.json"
    if info.exists():
        try:
            fp = ps.load_json(info).get("fingerprint", {})
            res.record(item, "Postgres run info", info, origin,
                       note=f"PostgreSQL {fp.get('server_version')}, parallel={fp.get('parallel')}, workers/gather={fp.get('workers_per_gather')}")
        except (ValueError, AttributeError):
            pass
    df = {}
    for m, r in rels.items():
        t = pd.read_csv(base / r)
        s = pd.Series(pd.to_numeric(t["Runtime"], errors="coerce").values, index=t["QueryID"].values)
        df[m] = s
        res.record(item, f"eval time {ps.LABELS.get(m, m)}", base / r, origin, n=int(s.notna().sum()), n_expected=70)
    return pd.DataFrame(df)


def fig5(res: ps.Resolver, out_dir: Path, formats: list[str]) -> list[str]:
    full = load_fig5_data(res)
    df = full.dropna()  # only queries with a runtime of all four methods (a failed query has none)
    if len(df) < len(full):
        print(f"fig5: queries left out (no runtime for all four methods): {sorted(set(full.index) - set(df.index))}")
    true = df["truecardinality"]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ratios = pd.concat([(df[m] / true).dropna() for m, _, _ in ps.FIG5_METHODS])
    rmin = float(ratios[ratios > 0].min()) if (ratios > 0).any() else 0.3
    # paper: 0.3x .. 10x; widen downwards to the next tick if a ratio is smaller
    top, bottom = 11.5, next((b for b in (0.28, 0.19, 0.095, 0.028, 0.0095) if b <= 0.9 * rmin), 0.9 * rmin)
    nb = len(ps.FIG5_METHODS)
    width = 0.8 / nb
    xlabels = []
    for i, (lo, hi, lab) in enumerate(ps.FIG5_BUCKETS):
        mask = (true > lo) & (true <= hi) if lo > 0 else (true <= hi)
        xlabels.append(f"{lab}\n(n={int(mask.sum())})")
        for j, (m, _, color) in enumerate(ps.FIG5_METHODS):
            r = (df.loc[mask, m] / true[mask]).dropna()
            if r.empty:
                continue
            x = i - 0.4 + width * (j + 0.5)
            bp = ax.boxplot([r.values], positions=[x], widths=width * 0.85, patch_artist=True,
                            flierprops=dict(marker="d", markersize=3, markerfacecolor="black", markeredgecolor="black"),
                            medianprops=dict(color="black", linewidth=0.9), zorder=3)
            _box_style(bp, color, "", lw=0.6)
            out = r[r > top]
            if len(out):
                ax.plot([x] * len(out), [top] * len(out), "o", color="red", markersize=3.5, clip_on=False, zorder=6)
                ax.text(x, top * 1.12, ", ".join(f"{v:.1f}x" for v in sorted(out, reverse=True)[:3]), fontsize=5.5, color="red",
                        ha="center", va="bottom", rotation=90, clip_on=False)
    ax.axhline(1, color="red", linestyle="--", linewidth=1.2, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    ticks = [t for t in (0.01, 0.03, 0.1, 0.2) if t >= bottom] + [0.3, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}x" if t < 0.1 else f"{t:.1f}x" for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(len(ps.FIG5_BUCKETS)))
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.5, len(ps.FIG5_BUCKETS) - 0.5)
    ax.set_ylabel("Relative Evaluation Time")
    ax.yaxis.grid(True, which="both", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    handles = [mpatches.Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l) for _, l, c in ps.FIG5_METHODS]
    ax.legend(handles=handles, loc="upper right")
    return _save(fig, out_dir, FIG_NAMES[5], formats)


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["paper", "reproduced"], default="reproduced",
                    help="read results/paper, or --results-dir with per-file fallback to results/paper (default: reproduced)")
    ap.add_argument("--figures", default="1,2,3,4,5", help="comma-separated figure numbers (default: 1,2,3,4,5)")
    ap.add_argument("--results-dir", default=str(ps.REPRO_DIR_DEFAULT), help="reproduced results (default: results/reproduced)")
    ap.add_argument("--paper-dir", default=str(ps.PAPER_DIR_DEFAULT), help="shipped paper results (default: results/paper)")
    ap.add_argument("--out", default=str(ps.REPO / "figures"),
                    help="output root (default: figures/); --source paper writes into <out>/paper/")
    ap.add_argument("--formats", default="pdf,png", help="output formats (default: pdf,png)")
    ap.add_argument("--quick", action="store_true", help="accepted for CLI uniformity (figures use whatever results exist)")
    args = ap.parse_args(argv)

    ps.apply_style()
    res = ps.Resolver(args.source, args.results_dir, args.paper_dir)
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = (Path.cwd() / out_root).resolve()
    out_dir = out_root / "paper" if args.source == "paper" else out_root
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    wanted = [int(x) for x in re.split(r"[,\s]+", args.figures.strip()) if x]

    print(f"make_figures: source={args.source}  inputs={ps.rel(res.main_dir)}"
          + (f" (fallback {ps.rel(res.paper_dir)})" if args.source == "reproduced" else "") + f"  out={ps.rel(out_dir)}")
    written, skipped, failed = {}, {}, {}
    for n in wanted:
        if n not in FIGS:
            print(f"fig{n}: unknown figure number, ignored")
            continue
        start = len(res.records)
        try:
            files = FIGS[n](res, out_dir, formats)
            written[f"fig{n}"] = files
            status = "written " + ", ".join(files)
        except Skip as e:
            skipped[f"fig{n}"] = str(e)
            status = f"SKIPPED: {e}"
            stale = [out_dir / f"{FIG_NAMES[n]}.{ext}" for ext in formats if (out_dir / f"{FIG_NAMES[n]}.{ext}").exists()]
            for f in stale:  # do not leave an older version of a figure that could not be rebuilt
                f.unlink()
            if stale:
                status += "  (removed stale " + ", ".join(ps.rel(f) for f in stale) + ")"
        except Exception as e:  # noqa: BLE001  (keep going with the other figures)
            failed[f"fig{n}"] = f"{type(e).__name__}: {e}"
            status = f"FAILED: {type(e).__name__}: {e}"
        print(f"fig{n} ({FIG_NAMES[n]}): {status}")
        for r in res.records[start:]:
            print(ps.fmt_record(r))

    prov = {
        "source": args.source,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "results_dir": ps.rel(res.repro_dir) if args.source == "reproduced" else None,
        "paper_dir": ps.rel(res.paper_dir),
        "out_dir": ps.rel(out_dir),
        "written": written,
        "skipped": skipped,
        "failed": failed,
        "inputs": res.records,
        "origin_legend": {
            "reproduced": "read from --results-dir",
            "paper-fallback": "missing in --results-dir, read from results/paper instead",
            "paper": "shipped paper result (source=paper, or competitor / ground truth that is never re-run)",
        },
    }
    out_root.mkdir(parents=True, exist_ok=True)
    pp = out_root / f"provenance_{args.source}.json"
    # keep the entries of figures that were not rebuilt in this run (e.g. --figures 4)
    try:
        old = json.loads(pp.read_text()) if pp.exists() else {}
    except (OSError, ValueError):
        old = {}
    if old.get("out_dir") == prov["out_dir"]:
        rebuilt = {f"fig{n}" for n in wanted}
        for key in ("written", "skipped", "failed"):
            for k, v in (old.get(key) or {}).items():
                if k not in rebuilt:
                    prov[key].setdefault(k, v)
        for k, v in (old.get("notes") or {}).items():  # e.g. why a figure is kept but cannot be rebuilt
            if k not in rebuilt:
                prov.setdefault("notes", {}).setdefault(k, v)
        prov["inputs"] = [r for r in old.get("inputs", []) if r.get("item") not in rebuilt] + prov["inputs"]
        prov["inputs"].sort(key=lambda r: r.get("item", ""))
    pp.write_text(json.dumps(prov, indent=1))
    print(f"provenance: {ps.rel(pp)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
