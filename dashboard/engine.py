"""Streamlit-free backend logic for the VecCore Interactive Web Dashboard.

Handles:
  - Auto-building and loading `data/flavors.vbin` + `data/flavors.meta.json`
  - Live C11 `VecStore` blend/search execution with microsecond timing
  - 64-bit bitmask packing, gatekeeper evaluation, and hex/binary HUD formatting
  - Pure-NumPy centered SVD/PCA 2D projection (zero scikit-learn dependency)
  - Live `.vbin` / C11 arena telemetry and verified Phase 6 benchmark datasets
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _dir in (PYTHON_DIR, SCRIPTS_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from build_flavor_db import (  # noqa: E402
    DEFAULT_INPUT as DEFAULT_FLAVORS_JSON,
    DEFAULT_OUTPUT_BIN as DEFAULT_VBIN,
    DEFAULT_OUTPUT_META as DEFAULT_META,
    build_flavor_db,
)
from cli import FlavorCatalog  # noqa: E402
from veccore import Metric, VecStore, _resolve_library_path  # noqa: E402

METRIC_OPTIONS: dict[str, Metric] = {
    "Cosine Similarity": Metric.COSINE,
    "Euclidean Distance (L2)": Metric.EUCLIDEAN,
    "Dot Product": Metric.DOT,
}

# Default benchmark data: per-cell median of 3 runs x 150 queries (64D Top-10, single-threaded NumPy best strategy)
BENCHMARK_DATA: dict[str, Any] = {
    "environment": "AMD Ryzen 9 5900X (AVX2/FMA), GCC 14.2.0 (-O3 -march=native -fno-math-errno), Docker/WSL2 · Python 3.11.18 · NumPy 2.4.6 (1 BLAS thread)",
    "unfiltered_cosine": [
        {"size": 1000, "py_ms": 3.778, "np_ms": 0.023, "vc_ms": 0.022, "vc_qps": 46339, "vs_py": 175.1, "vs_np": 1.08},
        {"size": 10000, "py_ms": 37.673, "np_ms": 0.074, "vc_ms": 0.094, "vc_qps": 10676, "vs_py": 402.2, "vs_np": 0.79},
        {"size": 50000, "py_ms": 189.171, "np_ms": 0.298, "vc_ms": 0.420, "vc_qps": 2382, "vs_py": 450.7, "vs_np": 0.71},
    ],
    "filtered_cosine": [
        {"size": 1000, "py_ms": 0.495, "np_ms": 0.027, "vc_ms": 0.014, "vc_qps": 69339, "vs_py": 34.3, "vs_np": 1.89},
        {"size": 10000, "py_ms": 4.142, "np_ms": 0.056, "vc_ms": 0.034, "vc_qps": 29211, "vs_py": 121.0, "vs_np": 1.64},
        {"size": 50000, "py_ms": 23.087, "np_ms": 0.189, "vc_ms": 0.141, "vc_qps": 7096, "vs_py": 163.8, "vs_np": 1.34},
    ],
    "metrics_50k": [
        {"metric": "Cosine", "mode": "Unfiltered", "py_ms": 189.012, "np_ms": 0.297, "vc_ms": 0.417, "vc_qps": 2401, "vs_py": 453.8, "vs_np": 0.71},
        {"metric": "Cosine", "mode": "Filtered (~10%)", "py_ms": 23.703, "np_ms": 0.189, "vc_ms": 0.141, "vc_qps": 7071, "vs_py": 167.6, "vs_np": 1.34},
        {"metric": "Euclidean (L2)", "mode": "Unfiltered", "py_ms": 159.000, "np_ms": 0.320, "vc_ms": 0.346, "vc_qps": 2889, "vs_py": 459.4, "vs_np": 0.92},
        {"metric": "Euclidean (L2)", "mode": "Filtered (~10%)", "py_ms": 21.210, "np_ms": 0.210, "vc_ms": 0.129, "vc_qps": 7726, "vs_py": 163.9, "vs_np": 1.62},
        {"metric": "Dot Product", "mode": "Unfiltered", "py_ms": 115.316, "np_ms": 0.295, "vc_ms": 0.311, "vc_qps": 3214, "vs_py": 370.7, "vs_np": 0.95},
        {"metric": "Dot Product", "mode": "Filtered (~10%)", "py_ms": 15.639, "np_ms": 0.191, "vc_ms": 0.128, "vc_qps": 7828, "vs_py": 122.4, "vs_np": 1.50},
    ],
    "simd_scaling": [
        {"flags": "-O0", "cos_unfiltered_ms": 7.492, "cos_qps": 133, "cos_filtered_ms": 0.792, "l2_ms": 7.728, "dot_ms": 7.268},
        {"flags": "-O2", "cos_unfiltered_ms": 0.424, "cos_qps": 2358, "cos_filtered_ms": 0.129, "l2_ms": 0.387, "dot_ms": 0.338},
        {"flags": "-O3 -march=native -fno-math-errno", "cos_unfiltered_ms": 0.388, "cos_qps": 2577, "cos_filtered_ms": 0.126, "l2_ms": 0.325, "dot_ms": 0.278},
    ],
}


@dataclass(frozen=True)
class PCAModel:
    """Pure-NumPy centered SVD 2D projection model (zero scikit-learn dependency)."""

    mean: np.ndarray                 # shape (D,)
    components: np.ndarray           # shape (2, D)
    coords: np.ndarray               # shape (N, 2)
    explained_variance_pct: tuple[float, float]

    def project(self, vector: list[float] | np.ndarray) -> tuple[float, float]:
        arr = np.asarray(vector, dtype=np.float64)
        proj = (arr - self.mean) @ self.components.T
        return float(proj[0]), float(proj[1])


@dataclass
class DashboardContext:
    """Loaded C11 VecStore, catalog metadata, float32 matrix, and PCA model."""

    store: VecStore
    catalog: FlavorCatalog
    matrix: np.ndarray
    pca: PCAModel
    vbin_path: Path
    meta_path: Path
    lib_path: Path


@dataclass(frozen=True)
class EnrichedHit:
    rank: int
    index: int
    slug: str
    name: str
    category: str
    region: str
    score: float
    tags: list[str]
    shared_tags: list[str]
    bitmask: int
    notes: str


@dataclass(frozen=True)
class QueryOutcome:
    mode: str
    metric_label: str
    metric: Metric
    query_vector: list[float]
    query_pca_xy: tuple[float, float]
    item_a: dict[str, Any]
    item_b: dict[str, Any] | None
    weight_a: float
    req_mask: int
    exc_mask: int
    req_tags: list[str]
    exc_tags: list[str]
    passed_flags: list[bool]
    passed_count: int
    total_count: int
    latency_us: float
    hits: list[EnrichedHit]


def compute_pca_2d(matrix: np.ndarray) -> PCAModel:
    """Project an (N, D) vector matrix to 2D via centered SVD."""
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError(f"Expected 2D matrix with shape >= (2, 2), got {x.shape}")

    mean = np.mean(x, axis=0)
    centered = x - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]
    coords = centered @ components.T

    var = singular_values ** 2
    total_var = float(np.sum(var))
    if total_var > 0.0:
        ev1 = 100.0 * float(var[0]) / total_var
        ev2 = 100.0 * float(var[1]) / total_var
    else:
        ev1, ev2 = 0.0, 0.0

    return PCAModel(
        mean=mean,
        components=components,
        coords=coords,
        explained_variance_pct=(ev1, ev2),
    )


def format_bitmask_hex(mask: int) -> str:
    return f"0x{mask:016x}"


def format_bitmask_bin(mask: int) -> str:
    """Format a 64-bit integer as 8 space-separated bytes (MSB -> LSB)."""
    bits = f"{mask:064b}"
    return " ".join(bits[i : i + 8] for i in range(0, 64, 8))


def ensure_flavor_db(
    vbin_path: Path = DEFAULT_VBIN,
    meta_path: Path = DEFAULT_META,
    input_json: Path = DEFAULT_FLAVORS_JSON,
    lib_path: Path | None = None,
) -> None:
    """Compile `flavors.vbin` + `flavors.meta.json` automatically if missing."""
    if not vbin_path.is_file() or not meta_path.is_file():
        build_flavor_db(
            input_path=input_json,
            output_bin=vbin_path,
            output_meta=meta_path,
            verify=True,
            lib_path=lib_path,
        )


def load_dashboard_context(
    vbin_path: Path = DEFAULT_VBIN,
    meta_path: Path = DEFAULT_META,
    lib_path: Path | None = None,
) -> DashboardContext:
    """Load the live C11 `VecStore`, metadata catalog, and 2D PCA projection."""
    resolved_lib = _resolve_library_path(lib_path)
    ensure_flavor_db(vbin_path=vbin_path, meta_path=meta_path, lib_path=resolved_lib)

    catalog = FlavorCatalog.load(meta_path)
    store = VecStore.load(vbin_path, lib_path=resolved_lib)
    if store.count != catalog.count or store.dim != catalog.dim:
        store.close()
        raise RuntimeError(
            f".vbin ({store.count}x{store.dim}) does not match metadata ({catalog.count}x{catalog.dim})"
        )

    matrix = np.array(
        [store.get_vector(i) for i in range(store.count)],
        dtype=np.float32,
    )
    pca = compute_pca_2d(matrix)
    return DashboardContext(
        store=store,
        catalog=catalog,
        matrix=matrix,
        pca=pca,
        vbin_path=vbin_path,
        meta_path=meta_path,
        lib_path=resolved_lib,
    )


def evaluate_gatekeeper(
    catalog: FlavorCatalog,
    req_mask: int,
    exc_mask: int,
) -> tuple[list[bool], int]:
    """Evaluate `(item_mask & req_mask) == req_mask and (item_mask & exc_mask) == 0`."""
    passed = [
        ((item["bitmask"] & req_mask) == req_mask) and ((item["bitmask"] & exc_mask) == 0)
        for item in catalog.items
    ]
    return passed, sum(passed)


def run_dashboard_query(
    ctx: DashboardContext,
    *,
    mode: str,
    item_a_slug: str,
    item_b_slug: str | None = None,
    weight_a: float = 0.5,
    metric_label: str = "Cosine Similarity",
    top_k: int = 5,
    category_scope: str = "Ingredients only",
    require_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
) -> QueryOutcome:
    """Execute a live timed C11 blend/search query and enrich results for plotting."""
    if metric_label not in METRIC_OPTIONS:
        raise ValueError(f"Unsupported metric: {metric_label!r}")
    metric = METRIC_OPTIONS[metric_label]

    item_a = ctx.catalog.resolve_item(item_a_slug)
    item_b = ctx.catalog.resolve_item(item_b_slug) if (mode == "blend" and item_b_slug) else None
    if mode == "blend" and item_b is None:
        raise ValueError("Blend mode requires both item_a and item_b.")

    req_mask, req_tags = ctx.catalog.parse_tags(require_tags or [])
    exc_mask, exc_tags = ctx.catalog.parse_tags(exclude_tags or [])

    if category_scope == "Ingredients only":
        req_mask |= 1 << ctx.catalog.bitmask_flags["INGREDIENT"]
        if "INGREDIENT" not in req_tags:
            req_tags.append("INGREDIENT")
    elif category_scope == "Cuisines only":
        req_mask |= 1 << ctx.catalog.bitmask_flags["CUISINE"]
        if "CUISINE" not in req_tags:
            req_tags.append("CUISINE")

    if (req_mask & exc_mask) != 0:
        overlap = sorted(set(req_tags) & set(exc_tags))
        raise ValueError(
            f"Contradictory bitmask: tag(s) {', '.join(overlap) or 'conflict'} cannot be both REQUIRED and EXCLUDED."
        )

    passed_flags, passed_count = evaluate_gatekeeper(ctx.catalog, req_mask, exc_mask)
    source_ids = {item_a["index"]} | ({item_b["index"]} if item_b is not None else set())
    fetch_k = min(ctx.store.count, top_k + len(source_ids))

    # Time only the native C11 FFI calls (blend + search)
    if mode == "blend" and item_b is not None:
        t0 = time.perf_counter_ns()
        query_vec = ctx.store.blend(item_a["index"], item_b["index"], weight_a=weight_a)
        raw_hits = ctx.store.search(
            query_vec,
            top_k=fetch_k,
            metric=metric,
            required_mask=req_mask,
            excluded_mask=exc_mask,
        )
        latency_us = (time.perf_counter_ns() - t0) / 1000.0
    else:
        query_vec = ctx.store.get_vector(item_a["index"])
        q_arr = np.asarray(query_vec, dtype=np.float32)
        t0 = time.perf_counter_ns()
        raw_hits = ctx.store.search(
            q_arr,
            top_k=fetch_k,
            metric=metric,
            required_mask=req_mask,
            excluded_mask=exc_mask,
        )
        latency_us = (time.perf_counter_ns() - t0) / 1000.0

    filtered_hits = [h for h in raw_hits if h.id not in source_ids][:top_k]

    # Reference tags for highlighting shared attributes/aroma compounds
    ref_tag_set = set(item_a["tags"])
    if item_b is not None:
        ref_tag_set |= set(item_b["tags"])
    ignore_common = {"CUISINE", "INGREDIENT", "VEGAN", "GLUTEN_FREE"}

    enriched: list[EnrichedHit] = []
    for rank, hit in enumerate(filtered_hits, start=1):
        meta = ctx.catalog.by_index[hit.id]
        shared = [t for t in meta["tags"] if t in ref_tag_set and t not in ignore_common]
        enriched.append(
            EnrichedHit(
                rank=rank,
                index=hit.id,
                slug=meta["id"],
                name=meta["name"],
                category=meta["category"],
                region=meta["region"],
                score=hit.score,
                tags=list(meta["tags"]),
                shared_tags=shared,
                bitmask=int(meta["bitmask"]),
                notes=str(meta["notes"]),
            )
        )

    return QueryOutcome(
        mode=mode,
        metric_label=metric_label,
        metric=metric,
        query_vector=query_vec,
        query_pca_xy=ctx.pca.project(query_vec),
        item_a=item_a,
        item_b=item_b,
        weight_a=weight_a,
        req_mask=req_mask,
        exc_mask=exc_mask,
        req_tags=req_tags,
        exc_tags=exc_tags,
        passed_flags=passed_flags,
        passed_count=passed_count,
        total_count=ctx.catalog.count,
        latency_us=latency_us,
        hits=enriched,
    )


def get_engine_telemetry(ctx: DashboardContext) -> dict[str, Any]:
    """Inspect live C11 VecStore memory footprint and binary index metadata."""
    count = ctx.store.count
    capacity = ctx.store.capacity
    dim = ctx.store.dim
    float_arena_bytes = capacity * dim * 4
    mask_array_bytes = capacity * 8
    norms_array_bytes = capacity * 4
    active_payload_bytes = count * dim * 4 + count * 8 + count * 4
    vbin_bytes = ctx.vbin_path.stat().st_size if ctx.vbin_path.is_file() else 0

    return {
        "count": count,
        "capacity": capacity,
        "dim": dim,
        "float_arena_bytes": float_arena_bytes,
        "mask_array_bytes": mask_array_bytes,
        "norms_array_bytes": norms_array_bytes,
        "allocated_ram_bytes": float_arena_bytes + mask_array_bytes + norms_array_bytes,
        "active_payload_bytes": active_payload_bytes,
        "vbin_file_bytes": vbin_bytes,
        "vbin_path": str(ctx.vbin_path),
        "lib_path": str(ctx.lib_path),
    }


def format_top_axes(vector: list[float] | np.ndarray, dimensions: list[str], limit: int = 4) -> str:
    ranked = sorted(zip(dimensions, vector), key=lambda pair: pair[1], reverse=True)
    return ", ".join(f"{axis}={val:.2f}" for axis, val in ranked[:limit])
