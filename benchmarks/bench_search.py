#!/usr/bin/env python3
"""VecCore Phase 6 Benchmark Suite: Pure Python vs. NumPy vs. VecCore C11 (ctypes FFI).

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
# NumPy Baseline (Vectorized float32 matrix ops + np.argpartition)
# ---------------------------------------------------------------------------

def numpy_search(
    matrix: np.ndarray,
    masks: np.ndarray,
    query: np.ndarray,
    top_k: int,
    metric: Metric,
    required_mask: int = 0,
    excluded_mask: int = 0,
    row_norms: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    """Vectorized NumPy float32 Top-K search with optional bitmask filtering."""
    if top_k <= 0 or (required_mask & excluded_mask) != 0:
        return []

    filtered = (required_mask != 0) or (excluded_mask != 0)
    if filtered:
        req_u64 = np.uint64(required_mask)
        exc_u64 = np.uint64(excluded_mask)
        keep = ((masks & req_u64) == req_u64) & ((masks & exc_u64) == np.uint64(0))
        candidate_ids = np.flatnonzero(keep)
        if candidate_ids.size == 0:
            return []
        sub_mat = matrix[candidate_ids]
        sub_norms = row_norms[candidate_ids] if row_norms is not None else None
    else:
        candidate_ids = None
        sub_mat = matrix
        sub_norms = row_norms

    n_cand = sub_mat.shape[0]
    k = min(top_k, n_cand)

    if metric == Metric.COSINE:
        q_norm = float(np.linalg.norm(query))
        if q_norm == 0.0:
            scores = np.zeros(n_cand, dtype=np.float32)
        else:
            dots = sub_mat @ query
            norms = sub_norms if sub_norms is not None else np.linalg.norm(sub_mat, axis=1)
            denom = norms * np.float32(q_norm)
            scores = np.divide(
                dots,
                denom,
                out=np.zeros_like(dots, dtype=np.float32),
                where=denom != 0.0,
            )
            np.clip(scores, -1.0, 1.0, out=scores)
        higher_is_better = True
    elif metric == Metric.EUCLIDEAN:
        diffs = sub_mat - query
        scores = np.sqrt(np.einsum("ij,ij->i", diffs, diffs, optimize=True))
        higher_is_better = False
    else:  # Metric.DOT
        scores = sub_mat @ query
        higher_is_better = True

    if k < n_cand:
        if higher_is_better:
            part_idx = np.argpartition(-scores, k - 1)[:k]
            order = np.lexsort((part_idx, -scores[part_idx]))
        else:
            part_idx = np.argpartition(scores, k - 1)[:k]
            order = np.lexsort((part_idx, scores[part_idx]))
        top_local = part_idx[order]
    else:
        if higher_is_better:
            top_local = np.lexsort((np.arange(n_cand), -scores))
        else:
            top_local = np.lexsort((np.arange(n_cand), scores))

    if candidate_ids is not None:
        return [(int(candidate_ids[i]), float(scores[i])) for i in top_local]
    return [(int(i), float(scores[i])) for i in top_local]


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
    for i in range(count):
        store.add(matrix[i], bitmask=py_masks[i])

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
    print("## VecCore Phase 6 Benchmark Results\n")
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
            row_norms = np.linalg.norm(matrix, axis=1)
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
                np_hits = numpy_search(
                    matrix, masks_np, queries_np[0], top_k, Metric.COSINE, req, exc, row_norms
                )
                assert_top_k_parity(c_hits, py_hits, f"PurePython/{mode_name}/N={size}")
                assert_top_k_parity(c_hits, np_hits, f"NumPy/{mode_name}/N={size}")

                t_py = time_fn(
                    lambda q: pure_python_search(
                        py_vectors, py_masks, q, top_k, Metric.COSINE, req, exc
                    ),
                    q_py_slice,
                    warmup=1,
                )
                t_np = time_fn(
                    lambda q: numpy_search(
                        matrix, masks_np, q, top_k, Metric.COSINE, req, exc, row_norms
                    ),
                    queries_np,
                    warmup=warmup,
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
                        np_hits = numpy_search(
                            matrix,
                            masks_np,
                            queries_np[0],
                            top_k,
                            metric,
                            req,
                            exc,
                            row_norms if metric == Metric.COSINE else None,
                        )
                        assert_top_k_parity(c_hits, np_hits, f"NumPy/{metric.name}/{mode_name}")

                        t_py = time_fn(
                            lambda q: pure_python_search(
                                py_vectors, py_masks, q, top_k, metric, req, exc
                            ),
                            q_py_slice,
                            warmup=1,
                        )
                        t_np = time_fn(
                            lambda q: numpy_search(
                                matrix,
                                masks_np,
                                q,
                                top_k,
                                metric,
                                req,
                                exc,
                                row_norms if metric == Metric.COSINE else None,
                            ),
                            queries_np,
                            warmup=warmup,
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
                                "vc_ms": t_vc["median_ms"],
                                "vc_qps": t_vc["qps"],
                                "speedup_vs_py": t_py["median_ms"] / t_vc["median_ms"],
                                "ratio_vs_np": t_np["median_ms"] / t_vc["median_ms"],
                            }
                        )
        finally:
            store.close()

    # Print Markdown Table 1: Unfiltered Cosine
    print(f"### Table 1: Unfiltered Cosine Similarity Top-{top_k} ({dim}D)\n")
    print(
        "| Dataset Size | Pure Python (ms) | NumPy 1T (ms) | VecCore C11 FFI (ms) "
        "| VecCore QPS | Speedup vs. Python | vs. NumPy |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in unfiltered_rows:
        print(
            f"| {r['size']:,} | {r['py_ms']:.3f} | {r['np_ms']:.3f} | "
            f"{r['vc_ms']:.3f} (p95 {r['vc_p95_ms']:.3f}) | {r['vc_qps']:,.0f} | "
            f"**{r['speedup_vs_py']:.1f}x** | {r['ratio_vs_np']:.2f}x |"
        )
    print()

    # Print Markdown Table 2: Bitmask-Filtered Cosine (~10% selectivity)
    print(f"### Table 2: 64-Bit Bitmask-Filtered Cosine Top-{top_k} (~10% Selectivity, {dim}D)\n")
    print(
        "| Dataset Size | Pure Python (ms) | NumPy 1T (ms) | VecCore C11 FFI (ms) "
        "| VecCore QPS | Speedup vs. Python | vs. NumPy |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in filtered_rows:
        print(
            f"| {r['size']:,} | {r['py_ms']:.3f} | {r['np_ms']:.3f} | "
            f"{r['vc_ms']:.3f} (p95 {r['vc_p95_ms']:.3f}) | {r['vc_qps']:,.0f} | "
            f"**{r['speedup_vs_py']:.1f}x** | **{r['ratio_vs_np']:.2f}x** |"
        )
    print()

    # Print Markdown Table 3: All Metrics Breakdown at Largest Dataset Size
    print(f"### Table 3: All Metrics at {sizes[-1]:,} Vectors × {dim}D (Top-{top_k})\n")
    print(
        "| Metric | Mode | Pure Python (ms) | NumPy 1T (ms) | VecCore C11 FFI (ms) "
        "| VecCore QPS | Speedup vs. Python | vs. NumPy |"
    )
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in metric_50k_rows:
        print(
            f"| {r['metric']} | {r['mode']} | {r['py_ms']:.3f} | {r['np_ms']:.3f} | "
            f"{r['vc_ms']:.3f} | {r['vc_qps']:,.0f} | **{r['speedup_vs_py']:.1f}x** | "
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
