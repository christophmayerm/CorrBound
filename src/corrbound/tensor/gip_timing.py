"""Kernel-only timing of CorrBound's generalized inner products (GIP): Table 1 ("a" of "a + b") and the Fig 4 labels.

The GIP of a query is the list of all 2..5-way generalized inner products of its connected relation subsets
(DotProdStats), with CompressedTensor's tensor variant (default "all": every predicate of a relation plus the
unconstrained degree vector are candidates, each value is the minimum over the candidate combinations).

Timed implementation: the native C code of src/corrbound/native (libcorrnative.so; tensor_ip.c + ckernel.c), which
computes the same values as CompressedTensor.fetch_tensor_estimates (k >= 3: integer products and sums, exact below
2^53; 2-way: dot products of the float32 SVD embeddings accumulated in float64 instead of float32 BLAS, <= 2e-6
relative). `compare_dot_stats` checks every value of every query against the Python path.

What one timed call covers: nt_fetch times its three phases separately with CLOCK_MONOTONIC in C. Only the GIP phase is
reported: the candidate rows of every (alias, join column) from the already resolved predicate ids, the 2-way dots, the
3..5-way kernels (OpenMP, `threads`) and the minimum per relation subset. Not included: SQL parsing, the statistics and
MCV/histogram-id lookups (the other two phases), copying the results out, and any Python code.
Per query: `warmup` untimed calls, then `n_best` timed calls back to back; the reported time is the fastest call.

The blobs are built on demand from the pickles (python -m corrbound.native.export_blobs does the same):
  output/native/<bench>/tensor_<R>.bin   <- <tensor_dir>/dict_vectors_{k_way_join_<bench>_<R>,two_way_join_<bench>}.pkl
  output/native/<bench>/stat_index.bin   <- data/duckdb/<bench>_duckdb.db
A sidecar <blob>.source.json records size and mtime of the inputs; a changed input rebuilds the blob (the same
convention as scripts/run_estimation_optimized.py).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from corrbound.config.paths import CorrBoundPaths

DEFAULT_THREADS = 8
DEFAULT_N_BEST = 10
DEFAULT_WARMUP = 1
IMPLEMENTATION = ("native C, libcorrnative.so (src/corrbound/native: tensor_ip.c + ckernel.c), "
                  "GIP phase of nt_fetch timed in C")
TIMED_SCOPE = ("candidate degree-vector rows of every (alias, join column) from the resolved predicate ids, 2-way SVD "
               "dots, 3..5-way k-way kernels, min per relation subset; excludes SQL parsing, statistics and "
               "MCV/histogram-id lookups, result copy-out and Python")


def load_avg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def _src_info(paths) -> dict:
    return {str(p): [p.stat().st_size, int(p.stat().st_mtime)] if p.exists() else None for p in paths}


def ensure_native(benchmark: str, R: str, tensor_dir: Path, log=print) -> dict:
    """Build libcorrnative.so and the stat/tensor blobs of (benchmark, R) if missing or stale. Returns the provenance
    {"lib", "stat": {blob, inputs}, "tensor": {blob, inputs}}; raises RuntimeError if something cannot be built."""
    from corrbound.native import LIB_PATH, blob_paths

    repo = CorrBoundPaths.PROJ_ROOT_DIR
    if not LIB_PATH.exists():
        log(f"[gip-timing] {LIB_PATH.name} missing -> bash src/corrbound/native/build.sh")
        p = subprocess.run(["bash", str(LIB_PATH.parent / "build.sh")], capture_output=True, text=True)
        if p.returncode != 0 or not LIB_PATH.exists():
            raise RuntimeError(f"native build failed: {(p.stdout + p.stderr)[-500:]}")
    tensor_dir = Path(tensor_dir).resolve()
    stat_blob, tensor_blob = blob_paths(benchmark, R)
    db = CorrBoundPaths.DATA_DIR / "duckdb" / f"{CorrBoundPaths.WORKLOAD_TO_DB_MAP[benchmark]}_duckdb.db"
    kway = tensor_dir / f"dict_vectors_k_way_join_{benchmark}_{R}.pkl"
    twoway = tensor_dir / f"dict_vectors_two_way_join_{benchmark}.pkl"
    out = {"lib": str(LIB_PATH)}
    for part, blob, inputs in (("stat", stat_blob, [db]), ("tensor", tensor_blob, [kway, twoway])):
        missing = [str(p) for p in inputs if not p.exists()]
        if missing:
            raise RuntimeError(f"missing input(s) of the {part} blob: {missing}")
        src = _src_info(inputs)
        side = blob.with_suffix(".source.json")
        try:
            old = json.loads(side.read_text()) if side.exists() else None
        except ValueError:
            old = None
        if not blob.exists() or old != src:
            from corrbound.native.export_blobs import export_stat, export_tensor

            blob.parent.mkdir(parents=True, exist_ok=True)
            tmp = blob.with_name(f".{blob.name}.{os.getpid()}.tmp")
            t0 = time.perf_counter()
            try:
                if part == "stat":
                    export_stat(benchmark, db, tmp)
                else:
                    export_tensor(benchmark, str(R), tmp, False, tensor_dir)
                os.replace(tmp, blob)
            finally:
                tmp.unlink(missing_ok=True)
            side.write_text(json.dumps(src))
            log(f"[gip-timing] built {os.path.relpath(blob, repo)} ({blob.stat().st_size / 2**20:.0f} MiB, "
                f"{time.perf_counter() - t0:.1f} s)")
        out[part] = {"blob": str(blob), "inputs": src}
    return out


class NativeGIPTimer:
    """Kernel-only GIP timing of one (benchmark, R) with the native library (see the module docstring)."""

    def __init__(self, benchmark: str, R: str, tensor_dir: Path, threads: int = DEFAULT_THREADS,
                 n_best: int = DEFAULT_N_BEST, warmup: int = DEFAULT_WARMUP, variant: str | None = None, log=print):
        from corrbound.native import NativeEstimator

        self.provenance = ensure_native(benchmark, str(R), tensor_dir, log=log)
        self.ne = NativeEstimator(benchmark, R=str(R), threads=int(threads), corr_norms=False, variant=variant).load()
        self.variant = self.ne.variant
        self.n_best, self.warmup = max(1, int(n_best)), max(0, int(warmup))
        self.threads = self.set_threads(threads)

    def set_threads(self, n: int) -> int:
        self.threads = int(self.ne._lib.nt_set_threads(int(n)))
        return self.threads

    def time_query(self, sql: str) -> float:
        """Fastest GIP phase (seconds) over n_best timed native calls after `warmup` untimed ones."""
        fetch = self.ne.fetch_raw
        for _ in range(self.warmup):
            fetch(sql)
        return min(fetch(sql)["gip_us"] for _ in range(self.n_best)) * 1e-6

    def dot_stats(self, sql: str, join_graph) -> list:
        """The native DotProdStats of `sql`, with the pool ids of the Python JoinGraph."""
        _stats, dots, _t = self.ne.fetch(sql)
        return self.ne.remap_dot_stats(join_graph, dots)

    def close(self):
        self.ne.close()


def compare_dot_stats(native: list, python: list) -> dict:
    """Native vs Python DotProdStats [(pool_id, aliases, value)], matched by (pool_id, sorted aliases): counts and the
    largest relative difference |native - python| / max(|native|, |python|, 1), separately for 2-way and k >= 3."""
    py = {(int(p), tuple(sorted(a))): float(v) for p, a, v in python}
    nat = {(int(p), tuple(sorted(a))): float(v) for p, a, v in native}
    out = {"n_python": len(py), "n_native": len(nat), "n_missing": len(set(py) ^ set(nat)),
           "max_rel_diff_2way": 0.0, "max_rel_diff_kway": 0.0, "n_rel_diff_gt_1e-6": 0}
    for key, w in py.items():
        v = nat.get(key)
        if v is None:
            continue
        d = abs(v - w) / max(abs(v), abs(w), 1.0)
        k = "max_rel_diff_2way" if len(key[1]) == 2 else "max_rel_diff_kway"
        out[k] = max(out[k], d)
        out["n_rel_diff_gt_1e-6"] += d > 1e-6
    return out


def merge_parity(parts: list[dict]) -> dict:
    out = {"n_python": 0, "n_native": 0, "n_missing": 0, "max_rel_diff_2way": 0.0, "max_rel_diff_kway": 0.0,
           "n_rel_diff_gt_1e-6": 0}
    for p in parts:
        for k, v in p.items():
            out[k] = max(out[k], v) if k.startswith("max_") else out[k] + v
    return out
