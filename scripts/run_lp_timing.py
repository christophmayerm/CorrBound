#!/usr/bin/env python3
"""Table 1, LP part ("+ b" of the CorrBound rows, and the LpBound row): time LP build+solve of all
subqueries of each query with the C++ HiGHS runner on the LPs exported by scripts/export_lps.py.

Runs src/corrbound/cpp_solver/corrbound_parallel/build/corrbound_parallel
  --parallel   (all subquery LPs of a query solved concurrently, one warm HiGHS per OpenMP thread; per query 10 runs,
                the first dropped; the Table 1 number = mean over queries and timed runs of the per-query wall time)
  --sequential (the LPs one by one; gives the per-LP build/solve times and the estimates, which are
                checked against the Python/GLOP optimum of every subquery: |delta log2| <= 1e-9)
  --full-queries on the <B>_full export (parity of the full-query estimates only)
and writes
  <results-dir>/estimation_time/<B>/lp_<tag>_parallel.csv     query_id,run_id,total_time_ns  (runner output as-is)
  <results-dir>/estimation_time/<B>/lp_<tag>_sequential.csv   query_id,run_id,lattice,build_ns,solve_ns,estimate
  <results-dir>/estimation_time/<B>/summary_<B>.json          merged per estimator (see below)
with tag = <variant>_<B> (e.g. lp_corrbound_d_stats_parallel.csv). The full-query runner output goes
next to the LP JSONs (output/lp_json/<B>/<variant>[_R<R>]/runner_full_queries.csv).

summary_<B>.json: {estimator: {"lp_ms_mean_over_queries", "lp_ms": (same), "lp_ms_sequential_sum_mean",
"gip_ms" (from the GIP timing JSON of the accuracy run, if present), "n_queries", "threads", "load_avg",
"parity": {...}}}. CorrBound-s has LPs of its own (--variant corrbound_s, exported by
export_lps.py --variant corrbound_s from the seed-0 sketches: no join-corr-norm rows, only 2-/3-way
sketch rows). Until they are timed, a corrbound_d run writes a placeholder "corrbound_s" entry with
"reused_from": "corrbound_d" (CorrBound-d's LP time; the tables mark it); a measured corrbound_s entry is
never replaced by it.

The defaults follow the paper's LP timing runs: OpenMP's default thread count and wait policy, 10 runs per query of
which the first is dropped (--n-runs 9 timed runs), the mean over the queries and timed runs of an invocation;
lp_ms is the median of --repeats (default 5) such invocations, which keeps load bursts of a shared host out of the
number (with all cores in use, one stalled thread stalls a whole query). The -d/-e LPs are those of the most_selective tensor variant (export_lps.py --tensor-variant most_selective),
as in the paper's timing runs. On a loaded shared host, --threads N / --omp-wait-policy active / --repeats give
steadier numbers; the summary records the settings and the 1/5/15-min load averages before and after.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from export_lps import resolve_R, variant_dir_name  # noqa: E402

RUNNER = REPO / "src" / "corrbound" / "cpp_solver" / "corrbound_parallel" / "build" / "corrbound_parallel"
TOL_LOG2 = 1e-9     # "exact" (relative to max(1, |log2 estimate|))
SOLVER_TOL = 1e-6   # |delta log2| accepted as LP-solver tolerance (relative estimate difference < 7e-7)
S_SETTING = {"joblight": "r5_c4096", "stats": "r5_c512"}  # paper CorrBound-s sketch sizes


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["joblight", "stats"])
    ap.add_argument("--variant", required=True, choices=["lpbound", "corrbound_d", "corrbound_e", "corrbound_s"])
    ap.add_argument("--R", default=None, help="tensor rank (as for export_lps.py)")
    ap.add_argument("--tensor-variant", choices=["all", "most_selective"], default="most_selective",
                    help="-d/-e: tensor variant of the exported LPs (default most_selective, as in the paper's timing "
                         "runs; all: the LPs of the Fig 1 estimates)")
    ap.add_argument("--n-runs", type=int, default=9,
                    help="timed runs per query in --parallel mode; the runner adds one dropped first run (default 9: "
                         "the paper's 10 runs with the first dropped)")
    ap.add_argument("--repeats", type=int, default=5,
                    help="runner invocations for --parallel (default 5); each is the paper's procedure, lp_ms is the "
                         "median of their means (robust to load bursts of a shared host)")
    ap.add_argument("--seq-runs", type=int, default=3, help="timed runs per query in --sequential mode (default 3)")
    ap.add_argument("--threads", type=int, default=0,
                    help="OMP_NUM_THREADS for --parallel (default 0: OpenMP's default, all cores, as in the paper's "
                         "runs; on a loaded host more threads than idle cores make the timings 10-100x slower)")
    ap.add_argument("--omp-wait-policy", choices=["active", "passive", "default"], default="default",
                    help="OMP_WAIT_POLICY of the runner (default: unset, as in the paper's runs; active: idle OpenMP "
                         "threads spin, steadier on a loaded host)")
    ap.add_argument("--results-dir", default=None,
                    help="default results/reproduced (results/quick with --quick, so that a smoke test never "
                         "overwrites the full-run files)")
    ap.add_argument("--lp-root", default="output/lp_json", help="root of the exported LPs (default output/lp_json)")
    ap.add_argument("--runner", default=str(RUNNER), help="corrbound_parallel binary (scripts/build_cpp.sh)")
    ap.add_argument("--quick", action="store_true", help="use the --quick export (<variant>_quick, 3 queries); "
                    "3 timed parallel runs, 1 sequential run")
    ap.add_argument("--no-sequential", action="store_true", help="skip the --sequential run (and its parity check)")
    ap.add_argument("--no-full", action="store_true", help="skip the --full-queries parity run")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do nothing if lp_<tag>_parallel.csv exists and the summary has this estimator")
    return ap


def _run(cmd: list[str], env: dict) -> str:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-3000:] + p.stderr[-3000:])
        raise SystemExit(f"[run_lp_timing] runner failed ({p.returncode}): {' '.join(cmd)}")
    if p.stderr.strip():
        sys.stderr.write("[runner stderr] " + p.stderr.strip()[-2000:] + "\n")
    print(f"[run_lp_timing]   {cmd[1]} done in {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return p.stdout


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _log2(x: float) -> float:
    return math.log2(x) if x > 0 else float("nan")


def _parity(m, n_expected: int) -> dict:
    """Runner estimates (m.estimate_y) vs the Python/GLOP optimum (m.log2_objective) and vs the scipy/HiGHS
    re-solve of the same JSON (m.scipy_log2, from export_lps.py). |delta log2| <= 1e-9*max(1,|log2|) counts as
    exact; up to SOLVER_TOL (1e-6) as a solver-tolerance difference (GLOP and HiGHS stop at points that are
    feasible only up to their 1e-7 feasibility tolerances; export_lps.py shows that the exported JSON re-solved
    with GLOP gives the Python value exactly); larger differences, nan mismatches or missing LPs are failures."""
    out = {"n_compared": 0, "n_expected": n_expected}
    for ref in ("python", "scipy"):
        out.update({f"max_abs_log2_diff_vs_{ref}": None, f"n_exact_vs_{ref}": 0, f"n_solver_tolerance_vs_{ref}": 0})
    out["n_bad"] = 0
    has_scipy = "scipy_log2" in m.columns
    for _, r in m.iterrows():
        out["n_compared"] += 1
        e = _log2(float(r.estimate_y)) if r.estimate_y == r.estimate_y else float("nan")
        if r.log2_objective != r.log2_objective:  # Python LP not optimal: runner must say nan as well
            out["n_bad"] += int(e == e)
            continue
        for ref, val in (("python", r.log2_objective), ("scipy", r.scipy_log2 if has_scipy else float("nan"))):
            if val != val:
                continue
            d = abs(e - val)
            if d != d:
                out["n_bad"] += 1
                continue
            out[f"max_abs_log2_diff_vs_{ref}"] = max(d, out[f"max_abs_log2_diff_vs_{ref}"] or 0.0)
            if d <= TOL_LOG2 * max(1.0, abs(val)):
                out[f"n_exact_vs_{ref}"] += 1
            elif d <= SOLVER_TOL:
                out[f"n_solver_tolerance_vs_{ref}"] += 1
            else:
                out["n_bad"] += 1
    out["n_bad"] += n_expected - out["n_compared"]  # LPs the runner did not report
    return out


def _gip_json(results_dir: Path, B: str, variant: str, R: str | None) -> tuple[float | None, str | None]:
    """mean GIP ms of the accuracy (Python-path) run, if its timing JSON exists."""
    base = results_dir / "accuracy_acyclic" / B
    cands = []
    if variant in ("corrbound_d", "corrbound_e"):
        cands.append(base / f"gip_time_corrbound_d_{B}_R{R}.json")
    if variant == "corrbound_e":
        cands.append(base / f"gip_time_corrbound_e_{B}.json")
    if variant == "corrbound_s":
        cands.append(base / f"gip_time_corrbound_s_{B}_{S_SETTING[B]}.json")
    for c in cands:
        if c.exists():
            try:
                d = json.load(open(c))
                if d.get("mean_ms") is not None:
                    return float(d["mean_ms"]), _rel(c)
                secs = d.get("per_query_seconds") or []
                if secs:
                    return 1000.0 * sum(secs) / len(secs), _rel(c)
            except (OSError, ValueError):
                pass
    return None, None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(REPO)
    import numpy as np
    import pandas as pd

    B, variant = args.benchmark, args.variant
    R = resolve_R(variant, B, args.R)
    tv = args.tensor_variant if variant in ("corrbound_d", "corrbound_e") else "all"
    vdir = variant_dir_name(variant, R, args.quick, tv)
    default_R = variant == "lpbound" or variant == "corrbound_e" or R == resolve_R(variant, B, None)
    default_tv = tv == "most_selective" or variant not in ("corrbound_d", "corrbound_e")
    est_key = variant if default_R and default_tv else vdir   # e.g. corrbound_d, or corrbound_d_R50000_most_selective
    tag = f"{est_key}_{B}"
    lp_dir = (REPO / args.lp_root / B / vdir).resolve()
    results_dir = (REPO / (args.results_dir or ("results/quick" if args.quick else "results/reproduced"))).resolve()
    out_dir = results_dir / "estimation_time" / B
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"summary_{B}.json"
    par_csv, seq_csv = out_dir / f"lp_{tag}_parallel.csv", out_dir / f"lp_{tag}_sequential.csv"

    rep_path = lp_dir / "export_report.json"
    if args.quick and summary_path.exists():  # never replace a full-run entry by a 3-query smoke test
        try:
            old = json.load(open(summary_path)).get(est_key)
        except (OSError, ValueError):
            old = None
        if old and not old.get("quick"):
            print(f"[run_lp_timing] {_rel(summary_path)} holds a full run of {est_key}; not overwriting it with a "
                  f"--quick run (use another --results-dir, e.g. the default results/quick)", file=sys.stderr)
            return 4
    if args.skip_existing and par_csv.exists() and summary_path.exists() and rep_path.exists():
        try:  # skip only if the summary entry was measured on the current export
            old = json.load(open(summary_path)).get(est_key)
            if old and bool(old.get("quick")) == args.quick and \
                    old.get("export_created") == json.load(open(rep_path)).get("created"):
                print(f"[run_lp_timing] {_rel(par_csv)} and summary entry (same LP export) exist; skipping")
                return 0
        except (OSError, ValueError):
            pass

    if not rep_path.exists() or not json.load(open(rep_path)).get("complete"):
        print(f"[run_lp_timing] no complete LP export in {lp_dir}; run first:\n  .venv/bin/python scripts/export_lps.py "
              f"--benchmark {B} --variant {variant}" + (f" --R {R}" if variant == "corrbound_d" and not default_R else "")
              + (f" --tensor-variant {tv}" if tv != "all" else "")
              + (" --quick" if args.quick else ""),
              file=sys.stderr)
        return 2
    export_rep = json.load(open(rep_path))
    runner = Path(args.runner)
    if not runner.exists():
        print(f"[run_lp_timing] runner {runner} not found; build it with scripts/build_cpp.sh", file=sys.stderr)
        return 2

    n_par = 3 if args.quick else args.n_runs
    n_rep = 1 if args.quick else args.repeats
    n_seq = 1 if args.quick else args.seq_runs
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    env.pop("OMP_NUM_THREADS", None)
    if args.threads > 0:
        env["OMP_NUM_THREADS"] = str(args.threads)
    env.pop("OMP_WAIT_POLICY", None)
    if args.omp_wait_policy != "default":
        env["OMP_WAIT_POLICY"] = args.omp_wait_policy.upper()
    load_before = os.getloadavg()
    t0 = time.perf_counter()

    # ---- parallel (the Table 1 metric); the runner drops run 0 of every query -> pass n+1 (the paper's 10 runs)
    # The runner is invoked --repeats times (spread over time, against load spikes of a shared host); the runs
    # are concatenated with run_id renumbered 1..repeats*n_runs, i.e. the CSV is the runner output otherwise as-is.
    parts, per_invocation = [], []
    for rep in range(n_rep):
        # the runner's output goes to a local temp dir: with the output file on a network filesystem the timed
        # parallel runs were up to 10x slower on our host
        tmp_csv = Path(tempfile.gettempdir()) / f"corrbound_lp_{os.getpid()}_{tag}_parallel.rep{rep}.csv"
        out = _run([str(runner), "--parallel", "--n-runs", str(n_par + 1), "--input-dir",
                    str(lp_dir), "--benchmark", B, "--output-file", str(tmp_csv)], env)
        highs_version = out.splitlines()[0].strip() if out else None
        part = pd.read_csv(tmp_csv)
        tmp_csv.unlink()
        per_invocation.append(float((part.groupby("query_id").total_time_ns.mean() / 1e6).mean()))
        part["run_id"] = part["run_id"] + rep * n_par
        parts.append(part)
    par = pd.concat(parts).sort_values(["query_id", "run_id"])
    par.to_csv(par_csv, index=False)
    per_q = par.groupby("query_id").total_time_ns.mean() / 1e6
    lp_ms = float(np.median(per_invocation))
    entry = {
        "lp_ms_mean_over_queries": lp_ms,
        "lp_ms": lp_ms,
        "lp_ms_mean_all_invocations": float(per_q.mean()),
        "lp_ms_median_over_queries": float(per_q.median()),
        "lp_ms_mean_of_per_query_median": float((par.groupby("query_id").total_time_ns.median() / 1e6).mean()),
        "lp_ms_parallel_mean_of_per_query_min": float((par.groupby("query_id").total_time_ns.min() / 1e6).mean()),
        "n_queries": int(per_q.size),
        "n_lps": int(export_rep["n_lps"]),
        "n_runs_parallel": n_par,
        "repeats": n_rep,
        "lp_ms_per_invocation": per_invocation,
        "threads": args.threads or f"OpenMP default ({os.cpu_count()} cores)",
        "omp_wait_policy": args.omp_wait_policy,
        "tensor_variant": tv if variant in ("corrbound_d", "corrbound_e") else None,
    }

    # ---- sequential: per-LP times + estimates parity vs Python/GLOP
    parity = {"tol_exact_log2": TOL_LOG2, "tol_solver_log2": SOLVER_TOL}
    if not args.no_sequential:
        _run([str(runner), "--sequential", "--n-runs", str(n_seq + 1), "--input-dir", str(lp_dir), "--benchmark", B,
              "--output-file", str(seq_csv)], env)
        seq = pd.read_csv(seq_csv)
        seq["t_ns"] = seq.build_ns + seq.solve_ns
        per_qr = seq.groupby(["query_id", "run_id"]).t_ns.sum()
        entry["lp_ms_sequential_sum_mean"] = float((per_qr.groupby("query_id").median() / 1e6).mean())
        entry["lp_ms_sequential_per_lp_mean"] = float(seq.groupby(["query_id", "lattice"]).t_ns.median().mean() / 1e6)
        entry["n_runs_sequential"] = n_seq
        py = pd.read_csv(lp_dir / "python_estimates.csv")
        s1 = seq[seq.run_id == seq.run_id.min()][["query_id", "lattice", "estimate"]]
        m = py.merge(s1, left_on=["QueryID", "lattice"], right_on=["query_id", "lattice"], how="inner")
        parity["subqueries"] = _parity(m, int(export_rep["n_lps"]))

    # ---- full queries (parity only; output kept next to the LPs)
    if not args.no_full and (lp_dir / f"{B}_full").exists():
        full_csv = lp_dir / "runner_full_queries.csv"
        _run([str(runner), "--full-queries", "--n-runs", "2", "--input-dir", str(lp_dir), "--benchmark", f"{B}_full",
              "--output-file", str(full_csv)], env)
        fq = pd.read_csv(full_csv)
        fq = fq[fq.run_id == fq.run_id.min()]
        pyf = pd.read_csv(lp_dir / "python_estimates_full.csv")
        m = pyf.merge(fq, left_on="QueryID", right_on="query_id")
        parity["full_queries"] = _parity(m, len(pyf))
        parity["full_queries"]["build_solve_ms_mean"] = float(((fq.build_ns + fq.solve_ns) / 1e6).mean())
    parity["ok"] = all(parity[k]["n_bad"] == 0 for k in ("subqueries", "full_queries") if k in parity)
    parity["export_verify"] = export_rep.get("verify")

    load_after = os.getloadavg()
    try:
        uptime = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    except OSError:
        uptime = None
    gip_ms, gip_src = _gip_json(results_dir, B, variant, R)
    entry.update({
        "gip_ms": gip_ms, "gip_source": gip_src,
        "parity": parity,
        "load_avg": {"before": list(load_before), "after": list(load_after), "uptime_after": uptime},
        "runner_header": highs_version, "runner": os.path.relpath(runner, REPO), "lp_dir": os.path.relpath(lp_dir, REPO),
        "variant": variant, "R": R, "quick": args.quick, "export_created": export_rep.get("created"),
        "export_tensor_dir": export_rep.get("settings", {}).get("tensor_dir"), "export_pickles": export_rep.get("pickles"),
        "files": {"parallel": par_csv.name, "sequential": None if args.no_sequential else seq_csv.name},
        "wall_s": round(time.perf_counter() - t0, 1),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "lp_ms = median over the invocations (lp_ms_per_invocation) of the mean over queries and timed runs "
                "(n_runs; the first run of every query dropped) of the wall time of building and solving all subquery "
                "LPs of the query in parallel (C++ HiGHS, presolve off, JSON parsing excluded), as in the paper's runs. "
                "Shared host: see load_avg.",
    })

    summary = {}
    if summary_path.exists():
        try:
            summary = json.load(open(summary_path))
        except (OSError, ValueError):
            summary = {}
    summary[est_key] = entry
    if variant == "corrbound_s":
        entry["sketch_setting"] = S_SETTING[B]
    old_s = summary.get("corrbound_s")
    measured_s = isinstance(old_s, dict) and not old_s.get("reused_from")  # a timed corrbound_s entry: keep it
    if variant == "corrbound_d" and default_R and not measured_s:
        s_entry = {k: v for k, v in entry.items() if k not in ("gip_ms", "gip_source")}
        s_gip, s_src = _gip_json(results_dir, B, "corrbound_s", None)
        s_entry.update({"reused_from": "corrbound_d", "gip_ms": s_gip, "gip_source": s_src,
                        "sketch_setting": S_SETTING[B],
                        "note": "placeholder: CorrBound-s's own LPs were not timed, this is CorrBound-d's LP time. The "
                                "CorrBound-s LPs differ (no join-corr-norm rows, only 2-/3-way sketch rows): time them "
                                "with export_lps.py / run_lp_timing.py --variant corrbound_s."})
        summary["corrbound_s"] = s_entry
    tmp = summary_path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(tmp, summary_path)

    print(f"[run_lp_timing] {est_key} {B}: LP (all subqueries in parallel, {entry['threads']} threads) "
          f"{entry['lp_ms']:.3f} ms mean over {entry['n_queries']} queries; sequential sum "
          f"{entry.get('lp_ms_sequential_sum_mean', float('nan')):.3f} ms; parity ok={parity['ok']} "
          f"(C++ vs Python max |dlog2| sub {parity.get('subqueries', {}).get('max_abs_log2_diff_vs_python')}, "
          f"full {parity.get('full_queries', {}).get('max_abs_log2_diff_vs_python')}); "
          f"load {load_before[0]:.1f}->{load_after[0]:.1f}")
    print(f"[run_lp_timing] wrote {_rel(par_csv)}, {_rel(summary_path)}")
    return 0 if parity["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
