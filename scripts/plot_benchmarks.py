#!/usr/bin/env python3
"""Generate dark-mode high-DPI benchmark charts for VecCore's README.

Requires `matplotlib` (`pip install matplotlib`). By default, plots the numbers in
DEFAULT_DATA below. Pass `--json <path>` to plot fresh results exported by
`benchmarks/bench_search.py --json`, and `--env-label` to describe the machine.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "charts"

# Default numbers: per-cell median of 3 runs of `benchmarks/bench_search.py --queries 150`
# on AMD Ryzen 9 5900X (AVX2/FMA, Docker/WSL2, Linux 6.18.58, GCC 14.2.0, Python 3.11.18,
# NumPy 2.4.6, 1 BLAS thread), 64D, Top-10; SIMD tiers from median of 3x `make bench-simd`.
# Re-run on your own machine and pass `--json` (and `--env-label`) to replace them.
DEFAULT_ENV_LABEL = "AMD Ryzen 9 5900X (AVX2/FMA), GCC 14.2.0, Docker/WSL2"
DEFAULT_DATA: dict[str, Any] = {
    "filtered_cosine": [
        {"size": 1000, "py_ms": 0.495, "np_ms": 0.027, "vc_ms": 0.014, "ratio_vs_np": 1.89},
        {"size": 10000, "py_ms": 4.142, "np_ms": 0.056, "vc_ms": 0.034, "ratio_vs_np": 1.64},
        {"size": 50000, "py_ms": 23.087, "np_ms": 0.189, "vc_ms": 0.141, "ratio_vs_np": 1.34},
    ],
    "metrics_breakdown": [
        {"metric": "Cosine", "mode": "Unfiltered", "py_ms": 189.012, "np_ms": 0.297, "vc_ms": 0.417, "speedup_vs_py": 453.8, "ratio_vs_np": 0.71},
        {"metric": "Cosine", "mode": "Filtered (~10%)", "py_ms": 23.703, "np_ms": 0.189, "vc_ms": 0.141, "speedup_vs_py": 167.6, "ratio_vs_np": 1.34},
        {"metric": "Euclidean", "mode": "Unfiltered", "py_ms": 159.000, "np_ms": 0.320, "vc_ms": 0.346, "speedup_vs_py": 459.4, "ratio_vs_np": 0.92},
        {"metric": "Euclidean", "mode": "Filtered (~10%)", "py_ms": 21.210, "np_ms": 0.210, "vc_ms": 0.129, "speedup_vs_py": 163.9, "ratio_vs_np": 1.62},
        {"metric": "Dot", "mode": "Unfiltered", "py_ms": 115.316, "np_ms": 0.295, "vc_ms": 0.311, "speedup_vs_py": 370.7, "ratio_vs_np": 0.95},
        {"metric": "Dot", "mode": "Filtered (~10%)", "py_ms": 15.639, "np_ms": 0.191, "vc_ms": 0.128, "speedup_vs_py": 122.4, "ratio_vs_np": 1.50},
    ],
    "simd_scaling": [
        {
            "label": "-O0",
            "cos_unfiltered_ms": 7.492,
            "cos_qps": 133,
            "cos_filtered_ms": 0.792,
            "l2_unfiltered_ms": 7.728,
            "dot_unfiltered_ms": 7.268,
        },
        {
            "label": "-O2",
            "cos_unfiltered_ms": 0.424,
            "cos_qps": 2358,
            "cos_filtered_ms": 0.129,
            "l2_unfiltered_ms": 0.387,
            "dot_unfiltered_ms": 0.338,
        },
        {
            "label": "-O3 -march=native\n-fno-math-errno",
            "cos_unfiltered_ms": 0.388,
            "cos_qps": 2577,
            "cos_filtered_ms": 0.126,
            "l2_unfiltered_ms": 0.325,
            "dot_unfiltered_ms": 0.278,
        },
    ],
}

# GitHub-dark friendly palette with clear border so charts look crisp on light & dark themes
BG_FIG = "#0d1117"
BG_AX = "#161b22"
BORDER = "#30363d"
GRID = "#21262d"
TEXT = "#e6edf3"
MUTED = "#8b949e"

C_VECCORE = "#58a6ff"  # High-contrast cyan-blue
C_NUMPY = "#a371f7"    # Purple
C_PYTHON = "#f78166"   # Coral-amber
C_WIN = "#3fb950"      # Emerald callout green
C_O0 = "#f78166"
C_O2 = "#d29922"
C_O3 = "#58a6ff"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=TEXT, labelsize=9.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.set_axisbelow(True)


def plot_benchmark_comparison(data: dict[str, Any], out_path: Path) -> None:
    metrics = data["metrics_breakdown"]
    filtered = data["filtered_cosine"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.8),
        dpi=200,
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )
    fig.patch.set_facecolor(BG_FIG)
    fig.patch.set_edgecolor(BORDER)
    fig.patch.set_linewidth(1.5)

    # ---- Left Panel: 50,000 x 64D All Metrics (Log-Scale ms, Lower is Better) ----
    _style_axis(ax1)
    labels = [
        f"{row['metric']}\n({'Filtered' if 'Filter' in row['mode'] else 'Unfiltered'})"
        for row in metrics
    ]
    x = np.arange(len(labels))
    w = 0.26

    py_vals = [row["py_ms"] for row in metrics]
    np_vals = [row["np_ms"] for row in metrics]
    vc_vals = [row["vc_ms"] for row in metrics]

    b_py = ax1.bar(x - w, py_vals, width=w, label="Pure Python (stdlib)", color=C_PYTHON, edgecolor="none")
    b_np = ax1.bar(x, np_vals, width=w, label="NumPy (1 thread pinned)", color=C_NUMPY, edgecolor="none")
    b_vc = ax1.bar(x + w, vc_vals, width=w, label="VecCore C11 FFI", color=C_VECCORE, edgecolor="none")

    ax1.set_yscale("log")
    ax1.set_ylim(0.05, 850)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, which="major")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Median Query Latency (ms, log scale — lower is better)", fontsize=10, fontweight="bold")
    ax1.set_title("50,000 Vectors × 64D (Top-10): Latency by Metric & Filter", fontsize=11.5, fontweight="bold", pad=12)

    # Annotate bar values cleanly without overlap
    for bars, color in ((b_py, "#ffb4a2"), (b_np, "#d2a8ff"), (b_vc, "#a5d6ff")):
        for bar in bars:
            h = bar.get_height()
            fmt = f"{h:.0f}" if h >= 10 else f"{h:.2f}"
            ax1.annotate(
                fmt,
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=color,
                fontweight="bold",
            )

    # Place VecCore-beats-NumPy badges cleanly in the open space ABOVE the NumPy/VecCore pair
    for i, row in enumerate(metrics):
        vs_np = row.get("ratio_vs_np", row["np_ms"] / row["vc_ms"])
        vs_py = row.get("speedup_vs_py", row["py_ms"] / row["vc_ms"])
        anchor_y = max(row["np_ms"], row["vc_ms"])
        badge = f"{vs_np:.2f}x vs NumPy\n({vs_py:.0f}x vs Py)"
        win = vs_np > 1.0
        ax1.annotate(
            badge,
            xy=(x[i] + w * 0.5, anchor_y),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=C_WIN if win else MUTED,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#0f2417" if win else BG_FIG,
                edgecolor=C_WIN if win else BORDER,
                linewidth=0.85,
            ),
        )

    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=8.8,
    )

    # ---- Right Panel: Bitmask-Filtered Cosine Scaling (1k / 10k / 50k) ----
    _style_axis(ax2)
    sz_labels = [f"{r['size']:,}" for r in filtered]
    x2 = np.arange(len(sz_labels))
    w2 = 0.34

    np_f = [r["np_ms"] for r in filtered]
    vc_f = [r["vc_ms"] for r in filtered]

    bars_np2 = ax2.bar(x2 - w2 / 2, np_f, width=w2, label="NumPy 1T (best strategy)", color=C_NUMPY)
    bars_vc2 = ax2.bar(x2 + w2 / 2, vc_f, width=w2, label="VecCore C11 FFI (uint64 pre-filter)", color=C_VECCORE)

    ax2.set_ylim(0, max(np_f) * 1.38)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sz_labels, fontsize=9.5)
    ax2.set_xlabel("Dataset Size (64D vectors)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Median Latency (ms — lower is better)", fontsize=10, fontweight="bold")
    ax2.set_title("64-Bit Filtered Cosine (~10% Selectivity)\nvs. Best Single-Threaded NumPy", fontsize=11, fontweight="bold", pad=12)

    for bar, col in [(b, "#d2a8ff") for b in bars_np2] + [(b, "#a5d6ff") for b in bars_vc2]:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.3f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=col,
            fontweight="bold",
        )

    for i, r in enumerate(filtered):
        ratio = r.get("ratio_vs_np", r["np_ms"] / r["vc_ms"])
        top_y = max(r["np_ms"], r["vc_ms"])
        win = ratio > 1.0
        ax2.annotate(
            f"{ratio:.2f}x faster" if win else f"{1.0 / ratio:.2f}x slower",
            xy=(x2[i], top_y),
            xytext=(0, 20),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=C_WIN if win else MUTED,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#0f2417" if win else BG_FIG,
                edgecolor=C_WIN if win else BORDER,
                linewidth=0.9,
            ),
        )

    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=8.5,
    )

    fig.suptitle(
        f"VecCore C11 vs. NumPy (1 thread) & Pure Python — {data.get('env_label', DEFAULT_ENV_LABEL)}",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT,
        y=0.98,
    )
    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG, edgecolor=BORDER)
    plt.close(fig)


def plot_simd_scaling(data: dict[str, Any], out_path: Path) -> None:
    tiers = data["simd_scaling"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.8, 5.4),
        dpi=200,
        gridspec_kw={"width_ratios": [1.45, 1.0]},
    )
    fig.patch.set_facecolor(BG_FIG)
    fig.patch.set_edgecolor(BORDER)
    fig.patch.set_linewidth(1.5)

    # ---- Left Panel: Native C11 Latency Across Optimization Levels ----
    _style_axis(ax1)
    cats = ["Cosine\nUnfiltered", "Cosine\nFiltered (~10%)", "Euclidean L2\nUnfiltered", "Dot Product\nUnfiltered"]
    keys = ["cos_unfiltered_ms", "cos_filtered_ms", "l2_unfiltered_ms", "dot_unfiltered_ms"]

    x = np.arange(len(cats))
    w = 0.25
    colors = [C_O0, C_O2, C_O3]
    text_colors = ["#ffb4a2", "#f2cc60", "#a5d6ff"]
    legend_labels = ["-O0 (Unoptimized)", "-O2", "-O3 -march=native -fno-math-errno"]

    for idx, (tier, col, tcol, lbl) in enumerate(zip(tiers, colors, text_colors, legend_labels)):
        vals = [tier[k] for k in keys]
        offset = (idx - 1) * w
        bars = ax1.bar(x + offset, vals, width=w, label=lbl, color=col)
        for bar in bars:
            h = bar.get_height()
            fmt = f"{h:.2f}" if h >= 1.0 else f"{h:.3f}"
            ax1.annotate(
                fmt,
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=tcol,
                fontweight="bold",
            )

    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 35)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.2)
    ax1.set_ylabel("Median Native C11 Latency (ms, log scale)", fontsize=10, fontweight="bold")
    ax1.set_title("Native C11 Kernel Latency by Compiler Optimization Tier", fontsize=11.2, fontweight="bold", pad=12)

    # Speedup badges (-O0 -> -O3) placed cleanly in the open space above the -O2/-O3 pair
    for i, k in enumerate(keys):
        speedup = tiers[0][k] / tiers[2][k]
        anchor_y = max(tiers[1][k], tiers[2][k])
        ax1.annotate(
            f"{speedup:.1f}x vs -O0",
            xy=(x[i] + w * 0.5, anchor_y),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=C_WIN,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#0f2417", edgecolor=C_WIN, linewidth=0.85),
        )

    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor=BG_FIG,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=8.5,
    )

    # ---- Right Panel: Unfiltered Cosine Throughput (QPS) ----
    _style_axis(ax2)
    tier_labels = [t["label"] for t in tiers]
    qps_vals = [t["cos_qps"] for t in tiers]
    x2 = np.arange(len(tier_labels))

    bars2 = ax2.bar(x2, qps_vals, width=0.52, color=[C_O0, C_O2, C_O3])
    ax2.set_ylim(0, max(qps_vals) * 1.44)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tier_labels, fontsize=9)
    ax2.set_ylabel("Throughput (Queries / Second — higher is better)", fontsize=10, fontweight="bold")
    ax2.set_title("Unfiltered Cosine Throughput (50,000 × 64D)", fontsize=11.2, fontweight="bold", pad=12)

    for bar, qps, tcol in zip(bars2, qps_vals, text_colors):
        ax2.annotate(
            f"{qps:,} QPS",
            xy=(bar.get_x() + bar.get_width() / 2, qps),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=tcol,
            fontweight="bold",
        )

    ax2.text(
        0.5,
        0.95,
        "SLP auto-vectorized 8-lane kernels\n(strict IEEE-754, no -ffast-math)",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.3,
        color=TEXT,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_FIG, edgecolor=C_VECCORE, linewidth=0.9),
    )

    fig.suptitle(
        "VecCore SIMD & Compiler Optimization Scaling — 50,000 × 64D Native C11 (Top-10)",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT,
        y=0.98,
    )
    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG, edgecolor=BORDER)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate VecCore dark-mode benchmark PNG charts.")
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional JSON file exported by benchmarks/bench_search.py --json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for PNG charts (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--env-label",
        default=None,
        help="Machine description for the chart title (default: the DEFAULT_DATA machine).",
    )
    args = parser.parse_args(argv)

    data = dict(DEFAULT_DATA)
    if args.env_label is not None:
        data["env_label"] = args.env_label
    if args.json is not None:
        loaded = json.loads(args.json.read_text(encoding="utf-8"))
        if "filtered_cosine" in loaded:
            data["filtered_cosine"] = loaded["filtered_cosine"]
        if "metrics_breakdown" in loaded:
            data["metrics_breakdown"] = loaded["metrics_breakdown"]

    cmp_path = args.out_dir / "benchmark_comparison.png"
    simd_path = args.out_dir / "simd_scaling.png"

    plot_benchmark_comparison(data, cmp_path)
    plot_simd_scaling(data, simd_path)

    print(f"Wrote {cmp_path} ({cmp_path.stat().st_size:,} bytes)")
    print(f"Wrote {simd_path} ({simd_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
