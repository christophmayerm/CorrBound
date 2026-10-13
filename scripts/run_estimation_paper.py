#!/usr/bin/env python3
"""Estimation-time experiment of Table 1 (CorrBound rows "GIP + LP" and the LpBound row), on the GIP values and LPs
of the Python path (the Python estimator of the accuracy experiments).

What is timed (mean over the 70 JOBlight / 146 STATS queries):
  GIP  the generalized inner products of all connected 2..5-relation subsets of a query, kernel-only: the native C
       kernels (src/corrbound/native, corrbound.tensor.gip_timing), warm, best of N calls per query, measured by the
       accuracy experiment (benchmarks/experiments/accuracy_acyclic_tensor.py) on the same pickles and with the same
       tensor variant as the estimates; every value is checked against the Python path, whose own GIP time is kept
       in the JSON (python_paper_path). SQL parsing, statistics fetching and Python overhead are not included.
       CorrBound-s: the sketch arithmetic of all 2-/3-way joins, kernel-only (scripts/run_sketches.py).
  LP   build+solve of the Berge LPs of ALL connected subqueries of a query, solved in parallel by
       the C++ HiGHS runner (one warm HiGHS per thread), mean over queries of the per-query median.
(The whole native per-query pipeline, parsing and statistics included, is scripts/run_estimation_optimized.py.)

Steps per benchmark and estimator, each skipped when its outputs already exist (--force redoes them):
  (a) GIP timing + estimates: python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark B --R R
      -> <results-dir>/accuracy_acyclic/<B>/gip_time_corrbound_d_<B>_R<R>.json   (CorrBound-d/-e only; a JSON
      without the "implementation" field, i.e. an older Python-timed one, is redone)
  (b) LP export:  scripts/export_lps.py --benchmark B --variant V      -> output/lp_json/<B>/<V>[_R<R>]/
  (c) LP timing:  scripts/run_lp_timing.py --benchmark B --variant V   -> <results-dir>/estimation_time/<B>/
and finally prints Table-1-style lines, e.g.
  CorrBound-d  joblight: GIP 0.54 ms + LP 0.29 ms   (paper: 8.48 + 0.74)   [GIP: native C, 8 thread(s), best of 10]

Estimators: lpbound, corrbound_d (R: joblight 250000, stats 15000), corrbound_e (R = 9000000). CorrBound-s (not run
here) has LPs of its own (export_lps.py / run_lp_timing.py --variant corrbound_s; until they are timed, the table shows
CorrBound-d's LP time, marked in the caption) and its GIP time comes from scripts/run_sketches.py.
Measured run time from scratch (48-thread box): JOBlight ~10 min (LP exports 2.6-4.7 min per estimator, GIP/accuracy
runs ~1-2 min, LP timing ~10 s per estimator), STATS ~31 min (LP exports ~9-10 min per estimator, 2577 subqueries
through the Python path each; LP timing ~25 s per estimator); --quick (3-5 queries per step) takes ~15-30 s for both
benchmarks. The host may be shared: the JSONs record the load average of every timed step.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from export_lps import resolve_R  # noqa: E402
from run_lp_timing import _gip_json  # noqa: E402

N_QUERIES = {"joblight": 70, "stats": 146}
DEFAULT_THREADS = max(1, min(24, (os.cpu_count() or 2) // 2))
LABEL = {"lpbound": "LpBound", "corrbound_d": "CorrBound-d", "corrbound_s": "CorrBound-s", "corrbound_e": "CorrBound-e"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", nargs="+", default=["joblight", "stats"], choices=["joblight", "stats"],
                    help="benchmark(s) (default: joblight stats)")
    ap.add_argument("--estimators", default=None,
                    help="comma-separated subset of lpbound,corrbound_d,corrbound_e (default: all three; with --quick "
                         "lpbound,corrbound_d, because build_tensors.py --quick builds no R=9000000 pickle)")
    ap.add_argument("--R", default=None, help="tensor rank for corrbound_d (default: joblight 250000, stats 15000)")
    ap.add_argument("--results-dir", default=None,
                    help="default results/reproduced (results/quick with --quick)")
    ap.add_argument("--tensor-dir", default=None, help="pickle directory passed to the sub-steps "
                    "(default: their default, output/tensor_objs)")
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                    help=f"OpenMP threads of the LP runner (default min(24, nproc/2) = {DEFAULT_THREADS}, as reproduce.sh; "
                         "more threads than idle cores make the timings 10-100x slower)")
    ap.add_argument("--n-runs", type=int, default=10, help="timed parallel runs per query (default 10)")
    ap.add_argument("--quick", action="store_true", help="few queries in every step (smoke test; the LP exports go "
                    "to separate *_quick dirs and the results to results/quick unless --results-dir is given; "
                    "full-run entries are never overwritten by a --quick run)")
    ap.add_argument("--skip-gip", action="store_true", help="do not run the accuracy/GIP step (a)")
    ap.add_argument("--force", action="store_true", help="redo every step")
    ap.add_argument("--print-only", action="store_true", help="only print the Table 1 lines from existing outputs (and "
                    "refresh gip_ms/gip_source of the summaries; never in the read-only snapshot results/authors_run_*)")
    return ap


def _run(cmd: list[str]) -> int:
    print("[run_estimation_paper] $ " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, cwd=REPO).returncode
    print(f"[run_estimation_paper]   exit {rc} after {time.perf_counter() - t0:.0f} s", flush=True)
    return rc


def _gip_file(rd: Path, B: str, R: str) -> Path:
    return rd / "accuracy_acyclic" / B / f"gip_time_corrbound_d_{B}_R{R}.json"


def step_gip(args, rd: Path, B: str, variant: str, R: str) -> None:
    gf = _gip_file(rd, B, R)
    pkl = Path(args.tensor_dir or REPO / "output/tensor_objs") / f"dict_vectors_k_way_join_{B}_{R}.pkl"
    if not pkl.exists():
        print(f"[run_estimation_paper] (a) {B} {variant}: pending, tensor pickle {pkl} missing "
              f"(scripts/build_tensors.py --benchmark {B}; --quick builds only R={'15000' if B == 'stats' else '250000'})")
        return
    if gf.exists() and not args.force:
        try:
            d = json.load(open(gf))
            n_have = len(d.get("per_query_seconds") or []) if d.get("implementation") else 0  # older format: redo
        except (OSError, ValueError):
            n_have = 0
        if (args.quick and n_have) or n_have >= N_QUERIES[B]:  # a --quick GIP file does not count as a finished full run
            print(f"[run_estimation_paper] (a) {B} {variant}: {gf} exists ({n_have} queries); skip")
            return
    cmd = [sys.executable, "-m", "benchmarks.experiments.accuracy_acyclic_tensor", "--benchmark", B, "--R", R,
           "--results-dir", str(rd)]
    if args.quick:
        cmd.append("--quick")
    if args.tensor_dir:
        cmd += ["--tensor-dir", args.tensor_dir]
    probe = subprocess.run([sys.executable, "-m", "benchmarks.experiments.accuracy_acyclic_tensor", "--help"],
                           cwd=REPO, capture_output=True, text=True)
    if probe.returncode != 0 or "--results-dir" not in probe.stdout:
        print("[run_estimation_paper] (a) the accuracy module has no CLI here; run the GIP timing yourself:\n  "
              + " ".join(cmd))
        return
    if _run(cmd) != 0:
        print(f"[run_estimation_paper] (a) GIP/accuracy step failed for {B} {variant}; continuing with the LP steps")


def step_export(args, B: str, variant: str, R: str | None) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "export_lps.py"), "--benchmark", B, "--variant", variant]
    if variant == "corrbound_d" and R:
        cmd += ["--R", R]
    if args.quick:
        cmd.append("--quick")
    if args.force:
        cmd.append("--force")
    if args.tensor_dir and variant != "lpbound":
        cmd += ["--tensor-dir", args.tensor_dir]
    return _run(cmd)


def step_timing(args, rd: Path, B: str, variant: str, R: str | None) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "run_lp_timing.py"), "--benchmark", B, "--variant", variant,
           "--results-dir", str(rd), "--threads", str(args.threads), "--n-runs", str(args.n_runs)]
    if variant == "corrbound_d" and R:
        cmd += ["--R", R]
    if args.quick:
        cmd.append("--quick")
    if not args.force:
        cmd.append("--skip-existing")
    return _run(cmd)


def _paper(B: str, est: str):
    try:
        return json.load(open(REPO / "results" / "paper" / "paper_numbers.json"))["table1_estimation_time_ms"][est][B]
    except (OSError, ValueError, KeyError):
        return None


def _gip_method(path: Path | None) -> str:
    """'   [GIP: <implementation>, <threads> threads, best of <n>]' from a gip_time_*.json, if it records the method."""
    try:
        d = json.load(open(path)) if path else {}
    except (OSError, ValueError):
        return ""
    impl = d.get("implementation")
    if not impl:
        return "   [GIP: Python path, first call per query]" if d else ""
    return f"   [GIP: {impl.split(',')[0].split(' (')[0]}, {d.get('threads')} thread(s), best of {d.get('n_best')}]"


def print_table(rd: Path, benches: list[str], estimators: list[str]) -> None:
    """Print the Table 1 lines. The GIP part is read from the current GIP timing JSON of the accuracy / sketch run
    (it may be newer than the LP timing); the summary's gip_ms/gip_source are refreshed to match it, except in the
    authors' snapshot results/authors_run_* (tracked in git, read-only)."""
    snapshot = rd.name.startswith("authors_run_")
    print("\nTable 1 (ms per query incl. all connected subqueries, mean over queries; GIP kernel-only, LP C++ HiGHS)")
    for B in benches:
        sp = rd / "estimation_time" / B / f"summary_{B}.json"
        summ = json.load(open(sp)) if sp.exists() else {}
        changed = False
        for est in estimators + (["corrbound_s"] if "corrbound_d" in estimators else []):
            e, p = summ.get(est), _paper(B, est)
            lp = f"{e['lp_ms']:.2f} ms" if e and e.get("lp_ms") is not None else "pending"
            if est == "lpbound":
                print(f"  {LABEL[est]:<12} {B:<8}: LP {lp}   (paper: {p}, the value printed in the paper)")
                continue
            # GIP from the current timing JSON of the accuracy / sketch run (it may be newer than the summary)
            R = (e or {}).get("R") or (resolve_R(est, B, None) if est != "corrbound_s" else None)
            gip, src = _gip_json(rd, B, est, R)
            if e and gip is not None and (e.get("gip_ms"), e.get("gip_source")) != (gip, src):
                e["gip_ms"], e["gip_source"] = gip, src
                changed = True
            if gip is None and e:
                gip = e.get("gip_ms")
            gtxt = f"{gip:.2f} ms" if gip is not None else "pending"
            ptxt = f"{p['gip']} + {p['lp']}" if isinstance(p, dict) else str(p)
            extra = (" (LP: CorrBound-d's LP time; CorrBound-s's own LPs are timed with --with-sketches)"
                     if e and e.get("reused_from") else "")
            print(f"  {LABEL[est]:<12} {B:<8}: GIP {gtxt} + LP {lp}   (paper: {ptxt}){extra}{_gip_method(REPO / src if src else None)}")
        if changed and snapshot:
            print(f"  ({sp.relative_to(REPO) if sp.is_relative_to(REPO) else sp}: the snapshot is read-only, gip_ms/gip_source "
                  "not refreshed)")
        elif changed:
            tmp = sp.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                json.dump(summ, f, indent=1)
            os.replace(tmp, sp)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(REPO)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    rd = (REPO / (args.results_dir or ("results/quick" if args.quick else "results/reproduced"))).resolve()
    if args.estimators is None:
        args.estimators = "lpbound,corrbound_d" if args.quick else "lpbound,corrbound_d,corrbound_e"
    estimators = [e.strip() for e in args.estimators.split(",") if e.strip()]
    bad = [e for e in estimators if e not in ("lpbound", "corrbound_d", "corrbound_e")]
    if bad:
        print(f"unknown estimator(s) {bad}", file=sys.stderr)
        return 2
    status = {}
    if not args.print_only:
        for B in args.benchmark:
            for est in estimators:
                R = resolve_R(est, B, args.R if est == "corrbound_d" else None)
                if est != "lpbound" and not args.skip_gip:
                    step_gip(args, rd, B, est, R)
                rc = step_export(args, B, est, R)
                if rc == 3:
                    status[(B, est)] = "pending: tensor pickles missing (scripts/build_tensors.py --benchmark " + B + ")"
                    continue
                if rc not in (0, 1):
                    status[(B, est)] = f"export failed ({rc})"
                    continue
                rc = step_timing(args, rd, B, est, R)
                status[(B, est)] = "ok" if rc == 0 else f"timing exit {rc} (see parity in summary)"
                if rc == 2:
                    status[(B, est)] = "timing failed"
                elif rc == 4:
                    status[(B, est)] = "quick timing not stored: --results-dir holds a full run (use results/quick)"
    print_table(rd, args.benchmark, estimators)
    for (B, est), s in status.items():
        if s != "ok":
            print(f"  note: {B} {est}: {s}")
    return 0 if all(s == "ok" for s in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
