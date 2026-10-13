#!/usr/bin/env python3
"""Collect the result files of the CorrBound paper (SIGMOD 2026) into results/paper/.

AUTHORS ONLY: this maintainer script needs the authors' private working repositories
(not distributed), so a reviewer cannot run it. It was run once on the authors' machine
to copy the paper-run result files (which live in the authors' LpBound working repository
under the old ``lpbound_*`` names) into this repository under the naming convention of
``results/paper/`` and to write the provenance manifest ``docs/PAPER_RESULTS_MANIFEST.md``.
Its output is committed; reviewers use results/paper/ as shipped.

Only the Python standard library is used. Source repositories are only read.

Usage (from the repository root; all three source repositories are required):
    python scripts/collect_paper_results.py --source-lpbound /path/LpBound \\
        --source-corrbound /path/CorrBound --source-coreset /path/coreset-bound [--dest results/paper]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BENCHES = ("joblight", "stats")
COMPETITORS = ("lpbound", "safebound", "dbx", "duckdb", "postgres", "factorjoin",
               "bayescard", "deepdb", "neurocard", "flat", "truecardinality")
R_VALUES = {
    "joblight": (50000, 100000, 250000, 500000, 750000, 1000000, 9000000),
    "stats": (5000, 10000, 15000, 20000, 25000, 30000, 9000000),
}
R_DEFAULT = {"joblight": 250000, "stats": 15000}  # CorrBound-d in Fig 1 / Tables 1-2
R_EXACT = 9000000                                  # CorrBound-e
JOBLIGHT_FULL_RANK = 2528312                       # denominator of Fig 4 percentages
SKETCH_COLS = {"joblight": (4096, 16384), "stats": (512, 16384)}  # 4096/512 = paper
FIG3_BINS = (1000, 10000, 100000, 1000000)
BU_COMMIT = "caac65d"  # LpBound repo commit that contains the Fig-1 JOBlight files

# Numbers printed in the paper, used only for the sanity checks in the manifest.
PAPER_SPACE_MB = {("joblight", 50000): 66.41, ("joblight", 100000): 87.21,
                  ("joblight", 250000): 132.33, ("joblight", 500000): 196.68,
                  ("joblight", 750000): 254.46, ("joblight", 1000000): 308.14,
                  ("joblight", 9000000): 555.50, ("stats", 15000): 85.48,
                  ("stats", 9000000): 155.72}
PAPER_SKETCH = {"joblight": {"gip_ms": 1.9, "space_mb": 57.24, "time_s": 64.10},
                "stats": {"gip_ms": 1.08, "space_mb": 71.41, "time_s": 90.38}}
PAPER_UCI_MS = {"joblight": 602.7, "stats": 54.47}


class Collector:
    def __init__(self, lpbound: Path, corrbound: Path, dest: Path, manifest: Path):
        self.lp = lpbound
        self.cb = corrbound
        self.dest = dest
        self.manifest = manifest
        self.entries: list[tuple[str, str, str]] = []  # (dest, source, note)
        self.findings: list[str] = []
        self.missing: list[str] = []
        self.coreset: Path | None = None

    # ------------------------------------------------------------------ helpers
    def src_label(self, path: Path) -> str:
        path = Path(path)
        for root, tag in ((self.lp, "<LPBOUND>"), (self.cb, "<CORRBOUND>"), (self.coreset, "<CORESET>"), (REPO_ROOT, "<REPO>")):
            if root is None:
                continue
            try:
                return f"{tag}/{path.relative_to(root)}"
            except ValueError:
                pass
        return str(path)

    def out(self, rel: str) -> Path:
        p = self.dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def record(self, rel: str, sources, note: str = "") -> None:
        if not isinstance(sources, (list, tuple)):
            sources = [sources]
        self.entries.append((rel, "<br>".join(f"`{self.src_label(s)}`" for s in sources), note))

    def copy(self, src: Path, rel: str, note: str = "") -> bool:
        if not src.is_file():
            self.missing.append(self.src_label(src))
            return False
        shutil.copyfile(src, self.out(rel))
        self.record(rel, src, note or "byte-identical copy")
        return True

    @staticmethod
    def read_rows(src: Path, sep: str = ",", header: bool = True):
        with open(src, newline="") as f:
            rows = [[c.strip() for c in r] for r in csv.reader(f, delimiter=sep) if r]
        return (rows[0], rows[1:]) if header else (None, rows)

    def write_rows(self, rel: str, header, rows) -> None:
        with open(self.out(rel), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    def rewrite(self, src: Path, rel: str, header, cols=None, note: str = "",
                sep: str = ",", has_header: bool = True) -> list | None:
        """Copy a CSV keeping the value strings verbatim, only renaming/selecting columns."""
        if not src.is_file():
            self.missing.append(self.src_label(src))
            return None
        _, rows = self.read_rows(src, sep, has_header)
        if cols is not None:
            rows = [[r[i] for i in cols] for r in rows]
        self.write_rows(rel, header, rows)
        self.record(rel, src, note)
        return rows

    def write_json(self, rel: str, obj, sources, note: str = "") -> None:
        with open(self.out(rel), "w") as f:
            json.dump(obj, f, indent=1)
            f.write("\n")
        self.record(rel, sources, note)

    @staticmethod
    def load_estimates(path: Path) -> dict[str, float]:
        with open(path, newline="") as f:
            r = csv.reader(f)
            next(r)
            return {row[0].strip(): float(row[1]) for row in r if row}

    def true_cards(self, bench: str) -> dict[str, float]:
        return self.load_estimates(
            self.lp / f"results/accuracy_acyclic/{bench}/truecardinality_{bench}_full_estimations.csv")

    def competitors(self) -> None:
        for bench in BENCHES:
            base = self.lp / f"results/accuracy_acyclic/{bench}"
            for name in COMPETITORS:
                src = base / f"{name}_{bench}_full_estimations.csv"
                if not src.is_file():
                    if name in ("bayescard", "deepdb") and bench == "stats":
                        continue  # BayesCard/DeepDB do not support STATS (paper Fig 1)
                    self.missing.append(self.src_label(src))
                    continue
                note = "byte-identical copy (`QueryID,<name>_Estimate`)"
                if name == "safebound":
                    note += "; extra column safebound_InferenceTime kept (not used)"
                if name == "duckdb" and bench == "stats":
                    note += "; working-tree version (differs from LpBound git HEAD only in Q67: 1 vs 0, identical after max(1,.))"
                self.copy(src, f"accuracy_acyclic/{bench}/{name}_{bench}.csv", note)

    def corrbound_d(self) -> None:
        hdr = ["QueryID", "corrbound_Estimate"]
        lp_j = self.lp / "results/accuracy_acyclic/joblight"
        lp_s = self.lp / "results/accuracy_acyclic/stats"
        # --- JOBlight
        for R in (R_DEFAULT["joblight"], R_EXACT):
            bu = self.cb / f"results/accuracy_acyclic/joblight/lpbound_joblight_full_estimations_R{R}.csv"
            git_note = self.verify_bu(R, bu)
            self.rewrite(bu, f"accuracy_acyclic/joblight/corrbound_d_joblight_R{R}.csv", hdr,
                         note="Fig 1 input (read by the accuracy_acyclic_corr_analysis_chris notebook as "
                              f"`<LPBOUND>/results/accuracy_acyclic/joblight/bu/lpbound_joblight_full_estimations_R{R}.csv`; "
                              f"{git_note}); header renamed")
            if R == R_EXACT:
                self.rewrite(bu, "accuracy_acyclic/joblight/corrbound_e_joblight.csv", hdr,
                             note="CorrBound-e = R9000000 (Fig 1 input); header renamed")
        # --- STATS
        for R in R_VALUES["stats"]:
            src = lp_s / f"lpbound_stats_full_estimations_R{R}_intra_inter.csv"
            self.rewrite(src, f"accuracy_acyclic/stats/corrbound_d_stats_R{R}.csv", hdr,
                         note="the file the Fig 1 notebook reads for STATS (`*_intra_inter`); header renamed")
            if R == R_EXACT:
                self.rewrite(src, "accuracy_acyclic/stats/corrbound_e_stats.csv", hdr,
                             note="CorrBound-e = R9000000; header renamed")

    def verify_bu(self, R: int, bu: Path) -> str:
        rel = f"results/accuracy_acyclic/joblight/lpbound_joblight_full_estimations_R{R}.csv"
        try:
            blob = subprocess.run(["git", "-C", str(self.lp), "show", f"{BU_COMMIT}:{rel}"],
                                  capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return f"not checked against `<LPBOUND>` git {BU_COMMIT}"
        same = bu.is_file() and blob == bu.read_bytes()
        return (f"byte-identical to `<LPBOUND>` git `{BU_COMMIT}:{rel}`" if same
                else f"not identical to `<LPBOUND>` git `{BU_COMMIT}:{rel}`")

    def ucisketch(self) -> None:
        hdr = ["QueryID", "ucisketch_Estimate", "estimation_time_ms"]
        for bench in BENCHES:
            src = self.lp / f"results/accuracy_acyclic_uci_sketch_r5_c100000/{bench}/lpbound_{bench}_full_estimations.csv"
            rows = self.rewrite(src, f"accuracy_acyclic/{bench}/ucisketch_{bench}_r5_c100000.csv", hdr,
                                note="UCISketch 5x100k (Fig 1); header renamed (QueryId,lpbound_Estimate,"
                                     "dot_product_estimation_time -> QueryID,ucisketch_Estimate,estimation_time_ms). "
                                     "Negative estimates kept (paper adjusts them to 1)")
            if rows:
                t = statistics.fmean(float(r[2]) for r in rows)
                neg = sum(float(r[1]) < 0 for r in rows)
                self.findings.append(f"UCISketch 5x100k {bench}: mean estimation time {t:.2f} ms (paper Table 1: "
                                     f"{PAPER_UCI_MS[bench]}); {neg}/{len(rows)} negative estimates (paper: "
                                     f"{'4/70' if bench == 'joblight' else '27/146'}).")

    def sketch_prefiltered(self) -> None:
        for c in FIG3_BINS:
            src = self.lp / f"results/accuracy_acyclic_uci_sketch_r5_c{c}/stats/lpbound_stats_full_estimations.csv"
            self.rewrite(src, f"sketch_prefiltered/stats/ucisketch_stats_r5_c{c}.csv",
                         ["QueryID", "ucisketch_Estimate", "estimation_time_ms"],
                         note="Fig 3 UCISketch; header renamed")
            src = self.lp / f"results/lpbound_with_uci_sketch_bin_{c}/stats/lpbound_stats_full_estimations.csv"
            self.rewrite(src, f"sketch_prefiltered/stats/corrbound_s_stats_r5_c{c}.csv",
                         ["QueryID", "corrbound_Estimate"], cols=[0, 1],
                         note="Fig 3 CorrBound-s on pre-filtered input (read by sketch_special_settings notebook); "
                              "header renamed, dot_product_estimation_time column dropped")

    def corrbound_s(self) -> None:
        for bench in BENCHES:
            for c in SKETCH_COLS[bench]:
                d = self.lp / f"results/accuracy_acyclic_sketch_r5_c{c}/{bench}"
                tag = f"r5_c{c}"
                use = "paper setting (Fig 1, Tables 1-2)" if c != 16384 else "sketch shape 5x16384 (no figure or table)"
                rows = self.rewrite(d / f"lpbound_{bench}_full_estimations.csv",
                                    f"accuracy_acyclic/{bench}/corrbound_s_{bench}_{tag}.csv",
                                    ["QueryID", "corrbound_Estimate"], cols=[0, 1],
                                    note=f"CorrBound-s {use}; header renamed, time column moved to gip_time JSON")
                if not rows:
                    continue
                _, full = self.read_rows(d / f"lpbound_{bench}_full_estimations.csv")
                ms = [float(r[2]) for r in full]
                mean_ms = statistics.fmean(ms)
                self.write_json(f"accuracy_acyclic/{bench}/gip_time_corrbound_s_{bench}_{tag}.json",
                                {"per_query_seconds": [v / 1000.0 for v in ms], "mean_ms": mean_ms},
                                d / f"lpbound_{bench}_full_estimations.csv",
                                "column dot_product_estimation_time (ms; mean checked against Table 1) converted to seconds")
                self.copy(d / f"sketch_sizes_{bench}.json", f"precompute/{bench}/sketch_sizes_{tag}.json",
                          "byte-identical copy ({\"sketch_size\": MB})")
                self.copy(d / "lpbound_statistics_times.json", f"precompute/{bench}/sketch_time_{tag}.json",
                          "byte-identical copy (seconds per statistics step; sketch time = sketch_hash_sketches_generation)")
                if c == SKETCH_COLS[bench][0]:
                    size = json.load(open(d / f"sketch_sizes_{bench}.json"))["sketch_size"]
                    t = json.load(open(d / "lpbound_statistics_times.json")).get("sketch_hash_sketches_generation")
                    p = PAPER_SKETCH[bench]
                    self.findings.append(
                        f"CorrBound-s {bench} {tag}: mean GIP {mean_ms:.3f} ms (paper {p['gip_ms']}), "
                        f"space {size:.2f} MB (paper {p['space_mb']}), sketch build {t:.2f} s (paper {p['time_s']}).")

    def gip_times(self) -> None:
        for bench in BENCHES:
            for R in R_VALUES[bench]:
                if bench == "joblight":
                    src = self.lp / f"results/accuracy_acyclic/joblight/bu/dot_product_estimation_time_joblight_R{R}.json"
                    note = "from bu/, the directory of the Fig 1 JOBlight files"
                else:
                    src = self.lp / f"results/accuracy_acyclic/stats/dot_product_estimation_time_stats_R{R}.json"
                    note = "from the directory of the Fig 1 STATS files"
                if not src.is_file():
                    self.missing.append(self.src_label(src))
                    continue
                per_q = [float(v) for v in json.load(open(src))["dot_product_estimation_time"]]
                mean_ms = statistics.fmean(per_q) * 1000.0
                self.write_json(f"accuracy_acyclic/{bench}/gip_time_corrbound_d_{bench}_R{R}.json",
                                {"per_query_seconds": per_q, "mean_ms": mean_ms}, src, note)

    def cyclic(self) -> None:
        base = self.lp / "results/accuracy_cyclic"
        spec = [("dblp_undirected_8_inter_intra_4.txt", "corrbound_e_dblp.csv", ["query", "estimate"], [0, 1], ",", "CorrBound-e"),
                ("dblp_undirected_8.txt", "lpbound_dblp.csv", ["query", "estimate", "time_s"], [0, 1, 2], ",", "LpBound (3rd column = time in s)"),
                ("dbx_estimates.txt", "dbx_dblp.csv", ["query", "estimate"], [0, 1], ",", "DBX"),
                ("duckdb_estimates.txt", "duckdb_dblp.csv", ["query", "estimate"], [0, 1], ",", "DuckDB"),
                ("postgres_estimates.txt", "postgres_dblp.csv", ["query", "estimate"], [0, 1], ",", "Postgres"),
                ("true_cards.csv", "truecardinality_dblp.csv", ["query", "estimate"], [0, 1], "|",
                 "true cardinality: columns query|TrueCard of the '|'-separated file (runtime/split/plan columns dropped)")]
        for src, dst, hdr, cols, sep, note in spec:
            self.rewrite(base / src, f"accuracy_cyclic/{dst}", hdr, cols=cols, sep=sep, has_header=False,
                         note=f"Fig 2 {note}; headerless file -> CSV with header, values verbatim, row order kept")

    def estimation_time_raw(self) -> None:
        base = self.lp / "results/estimation_time"
        for f in sorted(base.iterdir()):
            if f.is_file() and f.stat().st_size > 0:
                self.copy(f, f"estimation_time/raw_lpbound_paper/{f.name}",
                          "byte-identical copy of an LpBound C++ LP timing file (ns); not used by the scripts")
        for bench in BENCHES:
            f = self.lp / f"results/accuracy_acyclic/{bench}/runtimes_{bench}_lpbound_optimized_full_queries.txt"
            self.copy(f, f"estimation_time/raw_lpbound_paper/{f.name}",
                      "byte-identical copy; C++ HiGHS runner, full queries, 4 runs, build/solve in ns")

    def sizes(self, coreset: Path) -> None:
        mb = lambda b: b / 1e6
        mib = lambda b: b / 2**20
        for bench in BENCHES:
            tensor = self.lp / "output/tensor_objs"
            two = tensor / f"dict_vectors_two_way_join_{bench}.pkl"
            two_cs = coreset / f"output/tensor_objs/dict_vectors_two_way_join_{bench}.pkl"
            srcs, out = [], {"note": ("sizes of the tensor pickles in the authors' repositories. mb = 1e6 bytes, "
                                      "mib = 2^20 bytes. corrbound_d_total = k-way pickle + two-way (SVD) pickle "
                                      "of the LpBound repo. paper_reported_mb = the numbers printed in the paper "
                                      "(MB = 2^20 bytes), see docs/PAPER_RESULTS_MANIFEST.md."),
                             "two_way_svd": None, "two_way_svd_coreset_bound": None, "k_way": {},
                             "corrbound_d_total_mb": {}, "corrbound_d_total_mib": {}, "paper_reported_mb": {}}
            for key, p in (("two_way_svd", two), ("two_way_svd_coreset_bound", two_cs)):
                if p.is_file():
                    b = p.stat().st_size
                    out[key] = {"file": p.name, "bytes": b, "mb": round(mb(b), 2), "mib": round(mib(b), 2)}
                    srcs.append(p)
                else:
                    self.missing.append(str(p))
            for R in R_VALUES[bench]:
                p = tensor / f"dict_vectors_k_way_join_{bench}_{R}.pkl"
                if not p.is_file():
                    self.missing.append(self.src_label(p))
                    continue
                b = p.stat().st_size
                srcs.append(p)
                out["k_way"][str(R)] = {"file": p.name, "bytes": b, "mb": round(mb(b), 2), "mib": round(mib(b), 2)}
                if out["two_way_svd"]:
                    tb = out["two_way_svd"]["bytes"]
                    out["corrbound_d_total_mb"][str(R)] = round(mb(b + tb), 2)
                    out["corrbound_d_total_mib"][str(R)] = round(mib(b + tb), 2)
                if (bench, R) in PAPER_SPACE_MB:
                    out["paper_reported_mb"][str(R)] = PAPER_SPACE_MB[(bench, R)]
            self.write_json(f"precompute/{bench}/sizes.json", out, srcs,
                            "computed: file sizes (st_size) of the tensor pickles")

    def subqueries(self) -> None:
        wl = REPO_ROOT / "benchmarks/workloads/joblight/joblight_subqueries.csv"
        _, wrows = self.read_rows(wl, sep="|")
        counters: dict[str, int] = {}
        wl_ids = []  # (QueryID, SubqueryID, Tables)
        for r in wrows:
            q = r[0]
            counters[q] = counters.get(q, 0) + 1
            wl_ids.append((q, counters[q], r[1]))
        # competitors (LpBound paper)
        # SubqueryID = the workload's id of the subquery with the same (QueryID, set of tables);
        # some files (bayescard, factorjoin) list the subqueries of a query in a different order.
        key = lambda q, tables: (q, frozenset(tables.split()))
        wl_key = {key(q, t): s for q, s, t in wl_ids}
        assert len(wl_key) == len(wl_ids), "table sets are not unique within a query"
        base = self.lp / "results/evaluation_time/subquery_estimations/joblight"
        for f in sorted(base.glob("*_subquery_estimations.csv")):
            m = f.name.replace("_subquery_estimations.csv", "")
            hdr, rows = self.read_rows(f)
            assert len(rows) == len(wl_ids), f
            out = [[r[0], wl_key[key(r[0], r[1])], r[1], r[2]] for r in rows]  # KeyError = unknown subquery
            assert len({(r[0], r[1]) for r in out}) == len(out), f
            in_order = sum(r[1] == w[1] and r[0] == w[0] for r, w in zip(out, wl_ids))
            self.write_rows(f"accuracy_acyclic/joblight/subqueries/{m}_joblight_subqueries.csv",
                            ["QueryID", "SubqueryID", "Tables", f"{m}_Estimate"], out)
            self.record(f"accuracy_acyclic/joblight/subqueries/{m}_joblight_subqueries.csv", f,
                        "SubqueryID added by matching (QueryID, set of tables) with the workload; row order of "
                        f"the source kept ({in_order}/{len(rows)} rows already in workload order)"
                        + ("; column mssql_Estimate renamed dbx_Estimate" if hdr[2] == "mssql_Estimate" else ""))

    def evaluation_time(self) -> None:
        base = self.lp / "results/evaluation_time/joblight"
        for f in sorted(base.glob("*_evaluation_time.csv")):
            self.copy(f, f"evaluation_time/joblight/{f.name}",
                      "byte-identical copy from the LpBound paper (QueryID,Runtime in s)")

    def paper_numbers(self) -> None:
        pn = {
            "source": "CorrBound (PACMMOD Vol. 4 No. 1 (SIGMOD 2026), Article 19), transcribed by hand from the PDF",
            "labels": {"lpbound": "LpBound", "safebound": "SafeBound", "corrbound_d": "CorrBound-d",
                       "corrbound_s": "CorrBound-s", "corrbound_e": "CorrBound-e", "ucisketch": "UCISketch",
                       "factorjoin": "FactorJoin", "bayescard": "BayesCard", "deepdb": "DeepDB"},
            "table1_estimation_time_ms": {
                "caption": "Wall-clock ms to estimate a query and all its connected subqueries, averaged over queries. "
                           "CorrBound variants: gip + lp. null = unavailable/unsupported.",
                "lpbound": {"joblight": 1.5, "stats": 1.6},
                "safebound": {"joblight": 13.0, "stats": 5.6},
                "corrbound_d": {"joblight": {"gip": 8.48, "lp": 0.74}, "stats": {"gip": 3.57, "lp": 0.96}},
                "corrbound_s": {"joblight": {"gip": 1.9, "lp": 0.74}, "stats": {"gip": 1.08, "lp": 0.94}},
                "corrbound_e": {"joblight": {"gip": 59.13, "lp": 0.75}, "stats": {"gip": 5.97, "lp": 0.96}},
                "ucisketch": {"joblight": 602.7, "stats": 54.47},
                "factorjoin": {"joblight": 166.5, "stats": 626},
                "bayescard": {"joblight": 21.7, "stats": None},
                "deepdb": {"joblight": 28.6, "stats": None},
            },
            "table2_precompute": {
                "caption": "Precompute time (s) and extra space (MB). CorrBound-d: rank 250k (15k); CorrBound-s: 5x4096 "
                           "(5x512) for JOBlight (STATS). null = unsupported.",
                "lpbound": {"joblight": [12.88, 1.25], "stats": [27.84, 4.76], "sm": [10.74, 0.34]},
                "safebound": {"joblight": [162.09, 1.75], "stats": [32.04, 5.94], "sm": None},
                "corrbound_d": {"joblight": [155.71, 132.33], "stats": [24.81, 85.48], "sm": [19.73, 7.28]},
                "corrbound_s": {"joblight": [64.10, 57.24], "stats": [90.38, 71.41], "sm": [19.73, 7.28]},
                "corrbound_e": {"joblight": [122.69, 555.50], "stats": [19.98, 155.72], "sm": [19.73, 7.28]},
                "ucisketch": {"joblight": [0, 0], "stats": [0, 0], "sm": None},
                "factorjoin": {"joblight": [4990.9, 22.8], "stats": [360.92, 8.2], "sm": None},
                "bayescard": {"joblight": [493.36, 1.6], "stats": None, "sm": None},
                "deepdb": {"joblight": [1191.2, 34.0], "stats": None, "sm": None},
                "value_order": ["time_s", "space_mb"],
            },
            "fig4_joblight_rank_sweep": [
                {"R": R, "retained_pct": pct, "space_mb": mbv, "gip_ms": ms}
                for R, pct, mbv, ms in ((50000, 1.98, 66.41, 3.2), (100000, 3.96, 87.21, 4.57),
                                        (250000, 9.89, 132.33, 8.48), (500000, 19.78, 196.68, 14.57),
                                        (750000, 29.66, 254.46, 20.6), (1000000, 39.55, 308.14, 26.2),
                                        (9000000, 100.0, 555.5, 59.13))],
            "fig4_full_rank_joblight": JOBLIGHT_FULL_RANK,
            "text_claims": {
                "fig1_corrbound_e_joblight_median_error": 1.5,
                "fig1_ucisketch_negative_estimates": {"joblight": "4/70", "stats": "27/146"},
                "fig3_stats_queries_per_num_relations": {"2": 6, "3": 32, "4": 50, "5": 28, "6": 26, "7": 4},
                "subqueries_per_query_range": {"joblight": [1, 26], "stats": [1, 75]},
                "svd_space_mb": 40,
            },
        }
        with open(self.out("paper_numbers.json"), "w") as f:
            json.dump(pn, f, indent=1)
            f.write("\n")
        self.record("paper_numbers.json", REPO_ROOT / "CorrBound.pdf",
                    "hand-transcribed numbers of Table 1, Table 2, the Fig 4 labels and a few other printed numbers")

    # ---------------------------------------------------------------- manifest
    def write_manifest(self) -> None:
        total = sum(p.stat().st_size for p in self.dest.rglob("*") if p.is_file())
        n_files = sum(1 for p in self.dest.rglob("*") if p.is_file())
        L = []
        L.append("# Provenance of `results/paper/`\n")
        L.append(f"Generated by `python scripts/collect_paper_results.py` on {date.today().isoformat()}. "
                 "Do not edit by hand; re-run the script instead.\n")
        L.append("`results/paper/` holds the result files the paper's figures and tables were made from, collected from the "
                 "authors' working repositories and renamed to the convention of `results/reproduced/`. "
                 "CorrBound was developed inside the LpBound code base, so its paper-run files are named `lpbound_*` "
                 "there. Values are copied verbatim (only headers renamed / columns selected), except where a note "
                 "says otherwise.\n")
        L.append("- `<LPBOUND>` = the authors' LpBound/CorrBound working repository of the paper (not public)")
        L.append("- `<CORRBOUND>` = the authors' older CorrBound repository (not public)")
        if self.coreset is not None:
            L.append("- `<CORESET>` = the authors' follow-up prototype repository (not public)")
        L.append("- `<REPO>` = this repository")
        L.append(f"- {n_files} files, {total / 1e6:.2f} MB in total.\n")
        L.append("## Notes\n")
        L.append("**CorrBound-d/-e files (JOBlight).** The Fig 1 notebook (`accuracy_acyclic_corr_analysis_chris`) reads "
                 "`<LPBOUND>/results/accuracy_acyclic/joblight/bu/lpbound_joblight_full_estimations_R{250000,9000000}.csv`. "
                 "They are committed in the LpBound repo (commit `caac65d`, 2025-07-14), and a byte-identical copy is in "
                 "`<CORRBOUND>/results/accuracy_acyclic/joblight/`; they are shipped as "
                 "`accuracy_acyclic/joblight/corrbound_d_joblight_R250000.csv` and `corrbound_e_joblight.csv` "
                 "(= `corrbound_d_joblight_R9000000.csv`).\n")
        L.append("**Not in `results/paper/`; produced by the package's experiments.** The CorrBound-d subquery "
                 "estimates (the Fig 5 input), from the accuracy experiment; the CorrBound-d Postgres evaluation "
                 "times (Fig 5) and the JOBlight-Q68 plans (Table 3), from the optional Postgres experiment; the "
                 "per-query LP build+solve timings of the CorrBound variants (the LP part of Table 1); the "
                 "precompute times of CorrBound-d/-e (Table 2) and the SM (DBLP) precompute numbers. "
                 "`evaluation_time/joblight/` holds the TrueCard, LpBound and Postgres files of the LpBound paper's "
                 "PostgreSQL run. `estimation_time/raw_lpbound_paper/` holds raw LpBound C++ LP timing files. The "
                 "numbers printed in the paper are in `paper_numbers.json`.\n")
        L.append("**Space.** CorrBound-d space = k-way pickle size + two-way (SVD) pickle size, in MB of 2^20 bytes "
                 "(two-way: 40.82 MB JOBlight, 43.14 MB STATS). `precompute/<bench>/sizes.json` records the printed "
                 "numbers as `paper_reported_mb`; `make_tables.py` and `make_figures.py` show these when they read "
                 "`results/paper/`. The other keys of that file are the sizes of the pickle files in the authors' "
                 "repositories, listed for reference.\n")
        L.append("Checks computed by the script (paper value in parentheses):\n")
        L += [f"- {x}" for x in self.findings]
        if self.missing:
            L.append("\nSource files that were expected but not found (not shipped):\n")
            L += [f"- `{m}`" for m in self.missing]
        L.append("\nNot included: `*_RMAX*`, `*_final*`, `stats/*_R{R}.csv` without suffix, the "
                 "other sketch shapes (r10..r100, c256..c8192), UCISketch 5x100 and "
                 "5x10M, `sketch_errors_*.csv`, `results/estimation_time/init.txt` (empty), `accuracy_cyclic/*.log`, "
                 "LP dumps `results/lps_*`, the STATS CorrBound-d subquery file (`*_R15000_final_subqueries.csv`, 2026).\n")
        L.append("## File list\n")
        L.append("| dest (under `results/paper/`) | source | notes |")
        L.append("|---|---|---|")
        for rel, src, note in sorted(self.entries):
            L.append(f"| `{rel}` | {src} | {note} |")
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        self.manifest.write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-lpbound", type=Path, required=True,
                    help="authors' LpBound working repository holding the paper-run results (private; read-only)")
    ap.add_argument("--source-corrbound", type=Path, required=True,
                    help="authors' older CorrBound repository (holds a copy of the Fig 1 JOBlight files; private; read-only)")
    ap.add_argument("--source-coreset", type=Path, required=True,
                    help="authors' follow-up prototype repository (only for the reference size of its two-way pickles)")
    ap.add_argument("--dest", type=Path, default=REPO_ROOT / "results/paper", help="destination directory")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "docs/PAPER_RESULTS_MANIFEST.md")
    a = ap.parse_args()
    for p in (a.source_lpbound, a.source_corrbound):
        if not p.is_dir():
            print(f"error: source directory {p} not found", file=sys.stderr)
            return 1
    c = Collector(a.source_lpbound.resolve(), a.source_corrbound.resolve(), a.dest.resolve(), a.manifest.resolve())
    c.coreset = a.source_coreset.resolve()
    c.competitors()
    c.corrbound_d()
    c.ucisketch()
    c.sketch_prefiltered()
    c.corrbound_s()
    c.gip_times()
    c.cyclic()
    c.estimation_time_raw()
    c.sizes(a.source_coreset)
    c.subqueries()
    c.evaluation_time()
    c.paper_numbers()
    c.write_manifest()
    print(f"wrote {len(c.entries)} files to {c.dest}; manifest {c.manifest}")
    for f in c.findings:
        print(" -", f)
    if c.missing:
        print("missing sources:", *c.missing, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
