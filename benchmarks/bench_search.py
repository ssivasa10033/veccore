#!/usr/bin/env python3
"""VecCore Benchmark Suite: Pure Python vs. NumPy vs. VecCore C11 (ctypes FFI).

The NumPy baseline is the fastest reasonable single-threaded implementation: it caches
row norms / squared norms outside the timed region and, for filtered queries, reports
the faster of a gather-then-score and a score-then-mask strategy (see `numpy_search`).

IMPORTANT: BLAS / OpenMP thread-count environment variables (`OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`)
are configured from `--numpy-threads` (default: 1) *before* importing `numpy`, ensuring
an apples-to-apples single-threaded comparison against single-threaded C11 `VecCore`.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Parse CLI arguments *before* importing NumPy so BLAS thread env vars apply.
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark VecCore C11 FFI vs. Pure Python and NumPy across 1k/10k/50k vectors."
    )
    parser.add_argument(
        "--sizes",
        default="1000,10000,50000",
        help="Comma-separated dataset sizes (default: 1000,10000,50000).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=64,
        help="Vector dimensionality (default: 64).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top neighbors to retrieve (default: 10).",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=30,
        help="Timed query count for VecCore and NumPy (default: 30).",
    )
    parser.add_argument(
        "--py-queries",
        type=int,
        default=5,
        help="Timed query count for Pure Python at >=10k vectors (default: 5).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Warmup queries per engine before timing (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    parser.add_argument(
        "--numpy-threads",
        type=int,
        default=1,
        help="BLAS/OpenMP thread cap for NumPy (default: 1; pass 0 for system default).",
    )
    parser.add_argument(
        "--lib-path",
        type=Path,
        default=None,
        help="Optional explicit path to libveccore shared library.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to export structured JSON benchmark results.",
    )
    return parser.parse_args(argv)


def _configure_blas_threads(num_threads: int) -> str:
    if num_threads > 0:
        val = str(num_threads)
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ[var] = val
        return f"{num_threads} (pinned)"
    return "default (unpinned)"


_ARGS = _parse_args()
_BLAS_THREAD_LABEL = _configure_blas_threads(_ARGS.numpy_threads)

# Safe to import NumPy and VecCore after BLAS env vars are set.
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from veccore import Metric, VecStore  # noqa: E402

# ~10% selectivity mask spanning low and high 64-bit lanes:
# bit 0 (~50%), bit 16 (~50%), bit 34 (~50%) required; bit 38 (~20%) excluded -> ~10% match.
REQ_MASK = (1 << 0) | (1 << 16) | (1 << 34)
EXC_MASK = 1 << 38


# ---------------------------------------------------------------------------
# Pure Python Baseline (Idiomatic stdlib: list[list[float]] + math + heapq)
# ---------------------------------------------------------------------------

def pure_python_search(
    vectors: list[list[float]],
    masks: list[int],
    query: list[float],
    top_k: int,
    metric: Metric,
    required_mask: int = 0,
    excluded_mask: int = 0,
) -> list[tuple[int, float]]:
    """Idiomatic pure-Python Top-K vector search with 64-bit bitmask pre-filtering."""
    if top_k <= 0 or (required_mask & excluded_mask) != 0:
        return []

    q_norm = 0.0
    if metric == Metric.COSINE:
        q_norm = math.sqrt(sum(x * x for x in query))

    # Maintain exact VecCore tie-breaking: descending score (or ascending L2), then ascending id.
    # For heap key: higher tuple is better.
    heap: list[tuple[float, int, float]] = []  # (sort_score, -id, actual_score)
    dim = len(query)

    for idx in range(len(vectors)):
        item_mask = masks[idx]
        if (item_mask & required_mask) != required_mask:
            continue
        if (item_mask & excluded_mask) != 0:
            continue

        vec = vectors[idx]
        if metric == Metric.COSINE:
            if q_norm == 0.0:
                score = 0.0
            else:
                dot = 0.0
                norm_v_sq = 0.0
                for j in range(dim):
                    vj = vec[j]
                    dot += query[j] * vj
                    norm_v_sq += vj * vj
                if norm_v_sq == 0.0:
                    score = 0.0
                else:
                    score = dot / (q_norm * math.sqrt(norm_v_sq))
                    if score > 1.0:
                        score = 1.0
                    elif score < -1.0:
                        score = -1.0
            sort_key = score
        elif metric == Metric.EUCLIDEAN:
            sum_sq = 0.0
            for j in range(dim):
                diff = query[j] - vec[j]
                sum_sq += diff * diff
            score = math.sqrt(sum_sq)
            sort_key = -score
        else:  # Metric.DOT
            dot = 0.0
            for j in range(dim):
                dot += query[j] * vec[j]
            score = dot
            sort_key = score

        entry = (sort_key, -idx, score)
        if len(heap) < top_k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)

    heap.sort(reverse=True)
    return [(-neg_id, actual_score) for _, neg_id, actual_score in heap]


# ---------------------------------------------------------------------------
# NumPy Baseline: the fastest reasonable single-threaded NumPy implementation.
#
# Everything a NumPy user would cache is computed once, outside the timed region:
#   - Cosine: row-normalized matrix, so a query is one matrix-vector product (SGEMV).
#   - L2:     squared row norms, so ||x - q||^2 = ||x||^2 - 2 x.q + ||q||^2 is one SGEMV
#             (||q||^2 is constant per query and does not change the ranking). The best
#             k + 8 candidates are then re-scored exactly, so reported distances match.
#   - Filtered queries are timed with two strategies, and the faster one is reported:
#       "gather": copy the matching rows (matrix[ids]) and score only those;
#       "mask":   score every row with one SGEMV, then knock out non-matching rows.
# ---------------------------------------------------------------------------

class NumpyPrepared:
    """Per-dataset precomputation for the NumPy baseline (not timed)."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        norms = np.linalg.norm(matrix, axis=1).astype(np.float32)
        safe = np.where(norms == 0.0, np.float32(1.0), norms)
        self.normalized = np.ascontiguousarray(matrix / safe[:, None], dtype=np.float32)
        self.sq_norms = np.einsum("ij,ij->i", matrix, matrix).astype(np.float32)


_L2_REFINE_EXTRA = 8


def _top_k_order(scores: np.ndarray, k: int, higher_is_better: bool) -> np.ndarray:
    """Indices of the best `k` scores, ordered best-first with ascending-index ties."""
    n = scores.shape[0]
    key = -scores if higher_is_better else scores
    if k < n:
        part = np.argpartition(key, k - 1)[:k]
        return part[np.lexsort((part, key[part]))]
    return np.lexsort((np.arange(n), key))


def numpy_search(
    prep: NumpyPrepared,
    masks: np.ndarray,
    query: np.ndarray,
    top_k: int,
    metric: Metric,
    required_mask: int = 0,
    excluded_mask: int = 0,
    strategy: str = "gather",
) -> list[tuple[int, float]]:
    """Vectorized NumPy float32 Top-K search with optional bitmask filtering."""
    if top_k <= 0 or (required_mask & excluded_mask) != 0:
        return []

    filtered = (required_mask != 0) or (excluded_mask != 0)
    ids: np.ndarray | None = None
    keep: np.ndarray | None = None
    if filtered:
        req_u64 = np.uint64(required_mask)
        exc_u64 = np.uint64(excluded_mask)
        keep = ((masks & req_u64) == req_u64) & ((masks & exc_u64) == np.uint64(0))
        if strategy == "gather":
            ids = np.flatnonzero(keep)
            if ids.size == 0:
                return []

    def rows(arr: np.ndarray) -> np.ndarray:
        return arr[ids] if ids is not None else arr

    if metric == Metric.COSINE:
        q_norm = float(np.linalg.norm(query))
        if q_norm == 0.0:
            scores = np.zeros(rows(prep.sq_norms).shape[0], dtype=np.float32)
        else:
            scores = rows(prep.normalized) @ (query / np.float32(q_norm))
            np.clip(scores, -1.0, 1.0, out=scores)
        higher_is_better = True
    elif metric == Metric.EUCLIDEAN:
        scores = rows(prep.sq_norms) - np.float32(2.0) * (rows(prep.matrix) @ query)
        higher_is_better = False
    else:  # Metric.DOT
        scores = rows(prep.matrix) @ query
        higher_is_better = True

    n_valid = scores.shape[0]
    if keep is not None and ids is None:  # "mask" strategy: score all, drop non-matching
        n_valid = int(np.count_nonzero(keep))
        if n_valid == 0:
            return []
        scores[~keep] = -np.inf if higher_is_better else np.inf

    if metric == Metric.EUCLIDEAN:
        # Approximate shortlist from the SGEMV form, then exact distances for ranking.
        k_short = min(top_k + _L2_REFINE_EXTRA, n_valid)
        short = _top_k_order(scores, k_short, higher_is_better=False)
        global_ids = ids[short] if ids is not None else short
        diffs = prep.matrix[global_ids] - query
        exact = np.sqrt(np.einsum("ij,ij->i", diffs, diffs))
        order = np.lexsort((global_ids, exact))[: min(top_k, n_valid)]
        return [(int(global_ids[i]), float(exact[i])) for i in order]

    order = _top_k_order(scores, min(top_k, n_valid), higher_is_better)
    if ids is not None:
        return [(int(ids[i]), float(scores[i])) for i in order]
    return [(int(i), float(scores[i])) for i in order]


def time_numpy_best(
    prep: NumpyPrepared,
    masks: np.ndarray,
    queries: list[Any],
    top_k: int,
    metric: Metric,
    req: int,
    exc: int,
    warmup: int,
) -> tuple[dict[str, float], str]:
    """Time every applicable NumPy strategy; return the fastest and its name."""
    strategies = ("gather", "mask") if (req or exc) else ("gather",)
    best: tuple[dict[str, float], str] | None = None
    for strat in strategies:
        t = time_fn(
            lambda q, strat=strat: numpy_search(prep, masks, q, top_k, metric, req, exc, strat),
            queries,
            warmup=warmup,
        )
        if best is None or t["median_ms"] < best[0]["median_ms"]:
            best = (t, strat)
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Dataset Generation, Parity Verification & Timing Helpers
# ---------------------------------------------------------------------------

def generate_dataset(
    count: int,
    dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[list[float]], list[int], VecStore]:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((count, dim)).astype(np.float32)
    # Guarantee no accidental zero-norm vectors
    matrix[:, 0] += np.float32(0.1)

    raw_u64 = rng.integers(0, 1 << 63, size=count, dtype=np.uint64)
    masks_np = np.zeros(count, dtype=np.uint64)
    masks_np |= np.where((raw_u64 & np.uint64(1)) != 0, np.uint64(1 << 0), np.uint64(0))
    masks_np |= np.where((raw_u64 & np.uint64(2)) != 0, np.uint64(1 << 16), np.uint64(0))
    masks_np |= np.where((raw_u64 & np.uint64(4)) != 0, np.uint64(1 << 34), np.uint64(0))
    masks_np |= np.where(((raw_u64 >> np.uint64(8)) % np.uint64(5)) == 0, np.uint64(1 << 38), np.uint64(0))
    masks_np |= ((raw_u64 >> np.uint64(16)) & np.uint64(0xFF)) << np.uint64(40)

    py_vectors = matrix.tolist()
    py_masks = [int(m) for m in masks_np]

    store = VecStore(dim=dim, capacity=count, lib_path=_ARGS.lib_path)
    store.add_batch(matrix, masks_np)

    return matrix, masks_np, py_vectors, py_masks, store


def assert_top_k_parity(
    ref_hits: list[tuple[int, float]],
    other_hits: list[tuple[int, float]],
    label: str,
    atol: float = 1e-4,
) -> None:
    if len(ref_hits) != len(other_hits):
        raise AssertionError(f"{label}: length mismatch ({len(ref_hits)} vs {len(other_hits)})")
    for rank, ((id_a, sc_a), (id_b, sc_b)) in enumerate(zip(ref_hits, other_hits)):
        if id_a != id_b or abs(sc_a - sc_b) > atol:
            raise AssertionError(
                f"{label}: mismatch at rank {rank}: VecCore=({id_a}, {sc_a:.6f}) "
                f"vs other=({id_b}, {sc_b:.6f})"
            )


def time_fn(fn: Any, queries: list[Any], warmup: int) -> dict[str, float]:
    for w in range(min(warmup, len(queries))):
        fn(queries[w])

    samples_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter_ns()
        fn(q)
        t1 = time.perf_counter_ns()
        samples_ms.append((t1 - t0) * 1e-6)

    samples_ms.sort()
    median_ms = statistics.median(samples_ms)
    p95_idx = min(len(samples_ms) - 1, int(0.95 * (len(samples_ms) - 1)))
    p95_ms = samples_ms[p95_idx]
    qps = 1000.0 / median_ms if median_ms > 0.0 else 0.0
    return {"median_ms": median_ms, "p95_ms": p95_ms, "qps": qps}


def detect_cpu_info() -> tuple[str, str]:
    cpu_model = platform.processor() or platform.machine()
    simd_flags: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.lower().startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
        for line in text.splitlines():
            if line.lower().startswith("flags") and ":" in line:
                flag_set = set(line.split(":", 1)[1].split())
                for interesting in ("avx512f", "avx2", "fma", "avx", "sse4_2", "asimd", "neon"):
                    if interesting in flag_set:
                        simd_flags.append(interesting)
                break
    return cpu_model, (", ".join(simd_flags) if simd_flags else "unknown")


def main() -> int:
    sizes = [int(s.strip()) for s in _ARGS.sizes.split(",") if s.strip()]
    dim = _ARGS.dim
    top_k = _ARGS.top_k
    n_queries = _ARGS.queries
    py_queries_large = _ARGS.py_queries
    warmup = _ARGS.warmup

    cpu_model, simd_str = detect_cpu_info()
    print("## VecCore Benchmark Results\n")
    print(f"- **Host / OS:** `{platform.system()} {platform.release()} ({platform.machine()})`")
    print(f"- **CPU:** `{cpu_model}` | **SIMD Flags:** `{simd_str}`")
    print(
        f"- **Runtime:** `Python {platform.python_version()}`, `NumPy {np.__version__}`, "
        f"`NumPy BLAS threads={_BLAS_THREAD_LABEL}`"
    )
    print(
        f"- **Config:** `dim={dim}`, `top_k={top_k}`, `queries={n_queries}` "
        f"(Pure Python at >=10k: `{py_queries_large}` queries), `seed={_ARGS.seed}`\n"
    )

    q_rng = np.random.default_rng(_ARGS.seed + 999)
    queries_np = [q_rng.standard_normal(dim).astype(np.float32) for _ in range(n_queries)]
    queries_py = [q.tolist() for q in queries_np]

    unfiltered_rows: list[dict[str, Any]] = []
    filtered_rows: list[dict[str, Any]] = []
    metric_50k_rows: list[dict[str, Any]] = []

    for size in sizes:
        matrix, masks_np, py_vectors, py_masks, store = generate_dataset(
            size, dim, seed=_ARGS.seed + size
        )
        try:
            prep = NumpyPrepared(matrix)
            py_count = n_queries if size < 10000 else min(n_queries, py_queries_large)
            q_py_slice = queries_py[:py_count]

            # Calculate actual filtered selectivity
            keep_mask = ((masks_np & np.uint64(REQ_MASK)) == np.uint64(REQ_MASK)) & (
                (masks_np & np.uint64(EXC_MASK)) == np.uint64(0)
            )
            selectivity_pct = 100.0 * float(np.mean(keep_mask))

            for mode_name, req, exc, bucket in (
                ("Unfiltered", 0, 0, unfiltered_rows),
                (f"Filtered (~{selectivity_pct:.1f}%)", REQ_MASK, EXC_MASK, filtered_rows),
            ):
                # Parity verification before timing
                c_hits = [
                    (h.id, h.score)
                    for h in store.search(
                        queries_np[0],
                        top_k=top_k,
                        metric=Metric.COSINE,
                        required_mask=req,
                        excluded_mask=exc,
                    )
                ]
                py_hits = pure_python_search(
                    py_vectors, py_masks, queries_py[0], top_k, Metric.COSINE, req, exc
                )
                assert_top_k_parity(c_hits, py_hits, f"PurePython/{mode_name}/N={size}")
                for strat in ("gather", "mask"):
                    np_hits = numpy_search(
                        prep, masks_np, queries_np[0], top_k, Metric.COSINE, req, exc, strat
                    )
                    assert_top_k_parity(c_hits, np_hits, f"NumPy-{strat}/{mode_name}/N={size}")

                t_py = time_fn(
                    lambda q: pure_python_search(
                        py_vectors, py_masks, q, top_k, Metric.COSINE, req, exc
                    ),
                    q_py_slice,
                    warmup=1,
                )
                t_np, np_strategy = time_numpy_best(
                    prep, masks_np, queries_np, top_k, Metric.COSINE, req, exc, warmup
                )
                t_vc = time_fn(
                    lambda q: store.search(
                        q,
                        top_k=top_k,
                        metric=Metric.COSINE,
                        required_mask=req,
                        excluded_mask=exc,
                    ),
                    queries_np,
                    warmup=warmup,
                )

                bucket.append(
                    {
                        "size": size,
                        "selectivity_pct": selectivity_pct,
                        "py_ms": t_py["median_ms"],
                        "np_ms": t_np["median_ms"],
                        "np_strategy": np_strategy,
                        "vc_ms": t_vc["median_ms"],
                        "vc_p95_ms": t_vc["p95_ms"],
                        "vc_qps": t_vc["qps"],
                        "speedup_vs_py": t_py["median_ms"] / t_vc["median_ms"],
                        "ratio_vs_np": t_np["median_ms"] / t_vc["median_ms"],
                    }
                )

            # Full metric breakdown at largest dataset size
            if size == sizes[-1]:
                for metric in (Metric.COSINE, Metric.EUCLIDEAN, Metric.DOT):
                    for mode_name, req, exc in (
                        ("Unfiltered", 0, 0),
                        (f"Filtered (~{selectivity_pct:.1f}%)", REQ_MASK, EXC_MASK),
                    ):
                        c_hits = [
                            (h.id, h.score)
                            for h in store.search(
                                queries_np[0],
                                top_k=top_k,
                                metric=metric,
                                required_mask=req,
                                excluded_mask=exc,
                            )
                        ]
                        for strat in ("gather", "mask"):
                            np_hits = numpy_search(
                                prep, masks_np, queries_np[0], top_k, metric, req, exc, strat
                            )
                            assert_top_k_parity(
                                c_hits, np_hits, f"NumPy-{strat}/{metric.name}/{mode_name}"
                            )

                        t_py = time_fn(
                            lambda q: pure_python_search(
                                py_vectors, py_masks, q, top_k, metric, req, exc
                            ),
                            q_py_slice,
                            warmup=1,
                        )
                        t_np, np_strategy = time_numpy_best(
                            prep, masks_np, queries_np, top_k, metric, req, exc, warmup
                        )
                        t_vc = time_fn(
                            lambda q: store.search(
                                q,
                                top_k=top_k,
                                metric=metric,
                                required_mask=req,
                                excluded_mask=exc,
                            ),
                            queries_np,
                            warmup=warmup,
                        )
                        metric_50k_rows.append(
                            {
                                "size": size,
                                "metric": metric.name.title(),
                                "mode": mode_name,
                                "py_ms": t_py["median_ms"],
                                "np_ms": t_np["median_ms"],
                                "np_strategy": np_strategy,
                                "vc_ms": t_vc["median_ms"],
                                "vc_qps": t_vc["qps"],
                                "speedup_vs_py": t_py["median_ms"] / t_vc["median_ms"],
                                "ratio_vs_np": t_np["median_ms"] / t_vc["median_ms"],
                            }
                        )
        finally:
            store.close()

    # "vs. NumPy" > 1.00x means VecCore is faster than the best NumPy strategy.
    def np_cell(r: dict[str, Any]) -> str:
        return f"{r['np_ms']:.3f} ({r['np_strategy']})"

    print(f"### Table 1: Unfiltered Cosine Similarity Top-{top_k} ({dim}D)\n")
    print(
        "| Dataset Size | Pure Python (ms) | NumPy 1T, best (ms) | VecCore FFI (ms) "
        "| VecCore QPS | vs. Python | vs. NumPy |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in unfiltered_rows:
        print(
            f"| {r['size']:,} | {r['py_ms']:.3f} | {r['np_ms']:.3f} | "
            f"{r['vc_ms']:.3f} (p95 {r['vc_p95_ms']:.3f}) | {r['vc_qps']:,.0f} | "
            f"{r['speedup_vs_py']:.0f}x | {r['ratio_vs_np']:.2f}x |"
        )
    print()

    print(f"### Table 2: Bitmask-Filtered Cosine Top-{top_k} (~10% Selectivity, {dim}D)\n")
    print(
        "| Dataset Size | Pure Python (ms) | NumPy 1T, best (ms) | VecCore FFI (ms) "
        "| VecCore QPS | vs. Python | vs. NumPy |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in filtered_rows:
        print(
            f"| {r['size']:,} | {r['py_ms']:.3f} | {np_cell(r)} | "
            f"{r['vc_ms']:.3f} (p95 {r['vc_p95_ms']:.3f}) | {r['vc_qps']:,.0f} | "
            f"{r['speedup_vs_py']:.0f}x | {r['ratio_vs_np']:.2f}x |"
        )
    print()

    print(f"### Table 3: All Metrics at {sizes[-1]:,} Vectors x {dim}D (Top-{top_k})\n")
    print(
        "| Metric | Mode | Pure Python (ms) | NumPy 1T, best (ms) | VecCore FFI (ms) "
        "| VecCore QPS | vs. Python | vs. NumPy |"
    )
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in metric_50k_rows:
        print(
            f"| {r['metric']} | {r['mode']} | {r['py_ms']:.3f} | {np_cell(r)} | "
            f"{r['vc_ms']:.3f} | {r['vc_qps']:,.0f} | {r['speedup_vs_py']:.0f}x | "
            f"{r['ratio_vs_np']:.2f}x |"
        )
    print()

    if _ARGS.json is not None:
        payload = {
            "environment": {
                "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
                "cpu": cpu_model,
                "simd": simd_str,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "numpy_threads": _BLAS_THREAD_LABEL,
            },
            "config": {
                "sizes": sizes,
                "dim": dim,
                "top_k": top_k,
                "queries": n_queries,
                "seed": _ARGS.seed,
            },
            "unfiltered_cosine": unfiltered_rows,
            "filtered_cosine": filtered_rows,
            "metrics_breakdown": metric_50k_rows,
        }
        _ARGS.json.parent.mkdir(parents=True, exist_ok=True)
        _ARGS.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
