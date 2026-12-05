#!/usr/bin/env python3
"""VecCore Interactive Web Dashboard (Streamlit + Plotly + Live C11 ctypes FFI)."""

from __future__ import annotations

import atexit
import sys
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from engine import (  # noqa: E402
    BENCHMARK_DATA,
    METRIC_OPTIONS,
    DashboardContext,
    QueryOutcome,
    format_bitmask_bin,
    format_bitmask_hex,
    format_top_axes,
    get_engine_telemetry,
    load_dashboard_context,
    run_dashboard_query,
)

# GitHub-dark palette matching docs/charts/*.png
BG_FIG = "#0d1117"
BG_PLOT = "#161b22"
BORDER = "#30363d"
GRID = "#21262d"
TEXT = "#e6edf3"
MUTED = "#8b949e"

C_CYAN = "#58a6ff"
C_PURPLE = "#a371f7"
C_CORAL = "#f78166"
C_GREEN = "#3fb950"
C_GOLD = "#d29922"
C_BLOCKED = "#484f58"

_SCOPE_TO_ENGINE: dict[str, str] = {
    "Ingredients": "Ingredients only",
    "Cuisines": "Cuisines only",
    "Both": "All items",
}

st.set_page_config(
    page_title="VecCore — Flavor Profiles & Vector Search",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hud-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 14px 18px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.85rem;
        line-height: 1.55;
        color: #e6edf3;
    }
    .hud-label { color: #8b949e; font-weight: 600; }
    .hud-req   { color: #3fb950; font-weight: 700; }
    .hud-exc   { color: #f78166; font-weight: 700; }
    .hud-expr  { color: #58a6ff; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading VecCore C11 engine and flavor index...")
def _get_context() -> DashboardContext:
    ctx = load_dashboard_context()
    atexit.register(ctx.store.close)
    return ctx


def _build_radar_figure(ctx: DashboardContext, outcome: QueryOutcome) -> go.Figure:
    dims = ctx.catalog.dimensions
    theta = [*dims, dims[0]]

    def _close(vec: list[float]) -> list[float]:
        return [*vec, vec[0]]

    fig = go.Figure()

    vec_a = ctx.store.get_vector(outcome.item_a["index"])
    fig.add_trace(
        go.Scatterpolar(
            r=_close(vec_a),
            theta=theta,
            name=outcome.item_a["name"],
            line=dict(color=C_CORAL, width=2.2),
            fill="toself",
            fillcolor="rgba(247, 129, 102, 0.14)",
        )
    )

    if outcome.mode == "blend" and outcome.item_b is not None:
        vec_b = ctx.store.get_vector(outcome.item_b["index"])
        fig.add_trace(
            go.Scatterpolar(
                r=_close(vec_b),
                theta=theta,
                name=outcome.item_b["name"],
                line=dict(color=C_PURPLE, width=2.2),
                fill="toself",
                fillcolor="rgba(163, 113, 247, 0.14)",
            )
        )
        pct_a = int(round(outcome.weight_a * 100))
        fig.add_trace(
            go.Scatterpolar(
                r=_close(outcome.query_vector),
                theta=theta,
                name=f"Blended Target ({pct_a}/{100 - pct_a})",
                line=dict(color=C_CYAN, width=3.0),
                fill="toself",
                fillcolor="rgba(88, 166, 255, 0.22)",
            )
        )

    if outcome.hits:
        top1 = outcome.hits[0]
        vec_top1 = ctx.store.get_vector(top1.index)
        fig.add_trace(
            go.Scatterpolar(
                r=_close(vec_top1),
                theta=theta,
                name=f"#1 Match: {top1.name}",
                line=dict(color=C_GREEN, width=2.5, dash="dash"),
            )
        )

    fig.update_layout(
        paper_bgcolor=BG_FIG,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT, size=12),
        polar=dict(
            bgcolor=BG_PLOT,
            radialaxis=dict(
                visible=True,
                range=[0.0, 1.05],
                gridcolor=GRID,
                linecolor=BORDER,
                tickfont=dict(color=MUTED, size=10),
            ),
            angularaxis=dict(
                gridcolor=GRID,
                linecolor=BORDER,
                tickfont=dict(color=TEXT, size=11),
            ),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(13,17,23,0.8)",
            bordercolor=BORDER,
            borderwidth=1,
        ),
        margin=dict(l=55, r=55, t=65, b=35),
        height=490,
    )
    return fig


def _build_galaxy_figure(ctx: DashboardContext, outcome: QueryOutcome) -> go.Figure:
    coords = ctx.pca.coords
    ev1, ev2 = ctx.pca.explained_variance_pct
    top_hit_by_idx = {h.index: h for h in outcome.hits}
    qx, qy = outcome.query_pca_xy

    def _hover_text(item: dict[str, Any], status: str) -> str:
        vec = ctx.matrix[item["index"]]
        top_ax = format_top_axes(vec, ctx.catalog.dimensions, limit=4)
        return (
            f"<b>{item['name']}</b> ({item['category'].title()} · {item['region']})<br>"
            f"Status: {status}<br>"
            f"Top Flavors: {top_ax}<br>"
            f"Bitmask: {item['bitmask_hex']}<br>"
            f"<i>{item['notes']}</i>"
        )

    fig = go.Figure()

    # 1. Items excluded by the active tag filters
    blocked_idx = [i for i, ok in enumerate(outcome.passed_flags) if not ok]
    if blocked_idx:
        fig.add_trace(
            go.Scatter(
                x=coords[blocked_idx, 0],
                y=coords[blocked_idx, 1],
                mode="markers",
                name=f"Excluded by Filters ({len(blocked_idx)})",
                marker=dict(size=8, color=C_BLOCKED, opacity=0.40, symbol="circle"),
                text=[_hover_text(ctx.catalog.items[i], "Excluded by tag filters") for i in blocked_idx],
                hovertemplate="%{text}<extra></extra>",
            )
        )

    # 2. Items passing tag filters (Ingredients & Cuisines)
    for cat, label, color, symbol, size in (
        ("ingredient", "Eligible Ingredients", "#79c0ff", "circle", 10),
        ("cuisine", "Eligible Cuisines", C_PURPLE, "diamond", 12),
    ):
        idxs = [
            i
            for i, ok in enumerate(outcome.passed_flags)
            if ok and ctx.catalog.items[i]["category"] == cat and i not in top_hit_by_idx
        ]
        if idxs:
            fig.add_trace(
                go.Scatter(
                    x=coords[idxs, 0],
                    y=coords[idxs, 1],
                    mode="markers",
                    name=f"{label} ({len(idxs)})",
                    marker=dict(
                        size=size,
                        color=color,
                        opacity=0.82,
                        symbol=symbol,
                        line=dict(color=BG_FIG, width=1),
                    ),
                    text=[_hover_text(ctx.catalog.items[i], "Passed filters") for i in idxs],
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    # 3. Blend endpoints line (First Item <-> Second Item)
    if outcome.mode == "blend" and outcome.item_b is not None:
        ia, ib = outcome.item_a["index"], outcome.item_b["index"]
        fig.add_trace(
            go.Scatter(
                x=[float(coords[ia, 0]), float(coords[ib, 0])],
                y=[float(coords[ia, 1]), float(coords[ib, 1])],
                mode="lines+markers+text",
                name="Blended Pair (A ↔ B)",
                line=dict(color=C_CORAL, width=2, dash="dot"),
                marker=dict(size=13, color=C_CORAL, symbol="diamond-open", line=dict(width=2.5, color=C_CORAL)),
                text=[outcome.item_a["name"], outcome.item_b["name"]],
                textposition="top center",
                textfont=dict(color=C_CORAL, size=11),
                hoverinfo="text",
            )
        )

    # 4. Connector lines from Query/Blend star to each Top-K match
    if outcome.hits:
        line_x: list[float | None] = []
        line_y: list[float | None] = []
        for hit in outcome.hits:
            line_x.extend([qx, float(coords[hit.index, 0]), None])
            line_y.extend([qy, float(coords[hit.index, 1]), None])
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name="Top Matches",
                line=dict(color=C_GREEN, width=1.6, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        hit_idxs = [h.index for h in outcome.hits]
        fig.add_trace(
            go.Scatter(
                x=coords[hit_idxs, 0],
                y=coords[hit_idxs, 1],
                mode="markers+text",
                name=f"Top {len(outcome.hits)} Matches",
                marker=dict(
                    size=15,
                    color=C_GREEN,
                    symbol="circle",
                    line=dict(color="#ffffff", width=1.8),
                ),
                text=[f"#{h.rank} {h.name}" for h in outcome.hits],
                textposition="top center",
                textfont=dict(color=C_GREEN, size=11),
                customdata=[
                    _hover_text(
                        ctx.catalog.items[h.index],
                        f"Rank #{h.rank} ({outcome.metric_label}: {h.score:.4f})",
                    )
                    for h in outcome.hits
                ],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    # 5. Active Query / Blended Target star
    q_label = (
        f"Blend ({int(round(outcome.weight_a * 100))}/{100 - int(round(outcome.weight_a * 100))})"
        if outcome.mode == "blend"
        else f"Query: {outcome.item_a['name']}"
    )
    fig.add_trace(
        go.Scatter(
            x=[qx],
            y=[qy],
            mode="markers+text",
            name=q_label,
            marker=dict(
                size=19,
                color=C_CYAN,
                symbol="star",
                line=dict(color="#ffffff", width=1.5),
            ),
            text=[q_label],
            textposition="bottom center",
            textfont=dict(color=C_CYAN, size=12),
            hovertemplate=(
                f"<b>{q_label}</b><br>"
                f"Top Flavors: {format_top_axes(outcome.query_vector, ctx.catalog.dimensions)}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        paper_bgcolor=BG_FIG,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT, size=12),
        xaxis=dict(
            title=f"PC1 ({ev1:.1f}% variance explained)",
            gridcolor=GRID,
            zerolinecolor=BORDER,
            color=TEXT,
        ),
        yaxis=dict(
            title=f"PC2 ({ev2:.1f}% variance explained)",
            gridcolor=GRID,
            zerolinecolor=BORDER,
            color=TEXT,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(13,17,23,0.85)",
            bordercolor=BORDER,
            borderwidth=1,
        ),
        margin=dict(l=55, r=30, t=70, b=50),
        height=600,
    )
    return fig


def _build_benchmark_50k_figure(use_log: bool) -> go.Figure:
    rows = BENCHMARK_DATA["metrics_50k"]
    labels = [f"{r['metric']}<br>({r['mode']})" for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Pure Python (stdlib)",
            x=labels,
            y=[r["py_ms"] for r in rows],
            marker_color=C_CORAL,
            hovertemplate="%{x}<br>Pure Python: <b>%{y:.3f} ms</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="NumPy (1 thread pinned)",
            x=labels,
            y=[r["np_ms"] for r in rows],
            marker_color=C_PURPLE,
            hovertemplate="%{x}<br>NumPy 1T: <b>%{y:.3f} ms</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="VecCore C11 FFI",
            x=labels,
            y=[r["vc_ms"] for r in rows],
            marker_color=C_CYAN,
            customdata=[[r["vc_qps"], r["vs_py"], r["vs_np"]] for r in rows],
            hovertemplate=(
                "%{x}<br>VecCore C11 FFI: <b>%{y:.3f} ms</b> (%{customdata[0]:,} QPS)<br>"
                "Speedup: <b>%{customdata[1]:.1f}x</b> vs Python · <b>%{customdata[2]:.2f}x</b> vs NumPy<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        barmode="group",
        paper_bgcolor=BG_FIG,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT, size=12),
        title="50,000 Vectors × 64D (Top-10): Latency by Metric & Filter Mode (lower is better)",
        yaxis=dict(
            title="Median Latency (ms)",
            type="log" if use_log else "linear",
            gridcolor=GRID,
            color=TEXT,
        ),
        xaxis=dict(gridcolor=GRID, color=TEXT),
        legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
        margin=dict(l=55, r=25, t=75, b=55),
        height=430,
    )
    return fig


def _build_filtered_scaling_figure() -> go.Figure:
    rows = BENCHMARK_DATA["filtered_cosine"]
    sizes = [f"{r['size']:,}" for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="NumPy 1T (best strategy)",
            x=sizes,
            y=[r["np_ms"] for r in rows],
            marker_color=C_PURPLE,
            text=[f"{r['np_ms']:.3f} ms" for r in rows],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="VecCore C11 FFI (uint64 pre-filter)",
            x=sizes,
            y=[r["vc_ms"] for r in rows],
            marker_color=C_CYAN,
            text=[f"{r['vc_ms']:.3f} ms ({r['vs_np']:.2f}x)" for r in rows],
            textposition="outside",
        )
    )
    max_y = max(max(r["np_ms"], r["vc_ms"]) for r in rows)
    fig.update_layout(
        barmode="group",
        paper_bgcolor=BG_FIG,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT, size=12),
        title="64-Bit Filtered Cosine (~10% Selectivity): VecCore vs. NumPy 1T (Best Strategy)",
        xaxis=dict(title="Dataset Size (64D vectors)", color=TEXT),
        yaxis=dict(title="Median Latency (ms)", gridcolor=GRID, color=TEXT, range=[0, max_y * 1.25]),
        legend=dict(orientation="h", y=1.10, x=0.5, xanchor="center"),
        margin=dict(l=55, r=25, t=80, b=50),
        height=400,
    )
    return fig


def _build_simd_figure() -> go.Figure:
    rows = BENCHMARK_DATA["simd_scaling"]
    flags = [r["flags"] for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Cosine Unfiltered (ms)",
            x=flags,
            y=[r["cos_unfiltered_ms"] for r in rows],
            marker_color=C_CYAN,
            text=[f"{r['cos_unfiltered_ms']:.3f} ms" for r in rows],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Euclidean L2 Unfiltered (ms)",
            x=flags,
            y=[r["l2_ms"] for r in rows],
            marker_color=C_GREEN,
            text=[f"{r['l2_ms']:.3f} ms" for r in rows],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Dot Unfiltered (ms)",
            x=flags,
            y=[r["dot_ms"] for r in rows],
            marker_color=C_GOLD,
            text=[f"{r['dot_ms']:.3f} ms" for r in rows],
            textposition="outside",
        )
    )
    o0, opt = rows[0], rows[-1]
    speedups = [
        o0[col] / opt[col]
        for col in ("cos_unfiltered_ms", "cos_filtered_ms", "l2_ms", "dot_ms")
        if opt[col] > 0
    ]
    speedup_range = f"{min(speedups):.1f}x–{max(speedups):.1f}x vs {o0['flags']}"

    fig.update_layout(
        barmode="group",
        paper_bgcolor=BG_FIG,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT, size=12),
        title=f"Native C11 SIMD Scaling (50,000 × 64D, log-scale ms — {speedup_range})",
        yaxis=dict(title="Median Latency (ms, log scale)", type="log", gridcolor=GRID, color=TEXT),
        xaxis=dict(color=TEXT),
        legend=dict(orientation="h", y=1.10, x=0.5, xanchor="center"),
        margin=dict(l=55, r=25, t=80, b=50),
        height=400,
    )
    return fig


def main() -> None:
    try:
        ctx = _get_context()
    except FileNotFoundError as exc:
        st.error(
            f"Could not load VecCore C11 shared library: {exc}\n\n"
            "Run `make shared` (or launch via `Dockerfile.dashboard`) first."
        )
        st.stop()

    st.title("VecCore — Flavor Profiles & Vector Search")
    st.caption(
        "Blend two cuisines or search for similar ingredients in real time using a pure C11 vector engine—"
        "use the sidebar on the left to adjust blend balance, similarity metric, and tag filters."
    )

    # ---- Shared Sidebar Controls (synchronizes Tab 1 & Tab 2 live) ----
    all_items = ctx.catalog.items
    slug_to_label = {
        item["id"]: f"{item['name']} ({item['category'].title()})" for item in all_items
    }
    slug_to_name = {item["id"]: item["name"] for item in all_items}
    ordered_slugs = [item["id"] for item in all_items]
    default_a = ordered_slugs.index("sri_lankan_tamil") if "sri_lankan_tamil" in ordered_slugs else 0
    default_b = ordered_slugs.index("brazilian") if "brazilian" in ordered_slugs else 1

    selectable_tags = [
        flag
        for flag in ctx.catalog.bitmask_flags
        if flag not in ("CUISINE", "INGREDIENT")
    ]

    with st.sidebar:
        st.header("Search Controls")
        mode_choice = st.radio(
            "Mode",
            options=("Blend Two Items", "Find Similar Items"),
            index=0,
            help=(
                "Blend Two Items calls C11 vec_blend() + vec_search() to discover bridge items. "
                "Find Similar Items calls vec_search() directly on a single item."
            ),
        )
        mode = "blend" if mode_choice == "Blend Two Items" else "search"

        item_a_slug = st.selectbox(
            "First Item" if mode == "blend" else "Query Item",
            options=ordered_slugs,
            index=default_a,
            format_func=lambda s: slug_to_label[s],
        )

        item_b_slug: str | None = None
        weight_a = 0.5
        if mode == "blend":
            item_b_slug = st.selectbox(
                "Second Item",
                options=ordered_slugs,
                index=default_b,
                format_func=lambda s: slug_to_label[s],
            )
            weight_a = st.slider(
                "Blend Weight",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="Computes weight_a * First + (1 - weight_a) * Second inside C11 vec_blend().",
            )
            pct_a = int(round(weight_a * 100))
            st.caption(
                f"**{pct_a}%** {slug_to_name[item_a_slug]} + **{100 - pct_a}%** {slug_to_name[item_b_slug]}"
            )

        metric_label = st.selectbox(
            "Similarity Metric",
            options=list(METRIC_OPTIONS.keys()),
            help="Runs a metric-specialized scan loop in C11 vec_search() with cached L2 norms for Cosine.",
        )
        top_k = st.slider(
            "Number of Results",
            min_value=1,
            max_value=15,
            value=5,
            help="Maintained in-place with a zero-allocation bounded Top-K heap in C11.",
        )
        scope_label = st.radio(
            "Show Results From",
            options=("Ingredients", "Cuisines", "Both"),
            index=0 if mode == "blend" else 2,
            help="Sets the category bit in uint64_t required_mask before running float math.",
        )
        category_scope = _SCOPE_TO_ENGINE[scope_label]

        st.divider()
        st.subheader("Tag Filters")
        require_tags = st.multiselect(
            "Must Have Tags",
            options=selectable_tags,
            default=[],
            help="Every returned item must include ALL selected tags (C11 required_mask).",
        )
        exclude_tags = st.multiselect(
            "Must NOT Have Tags",
            options=selectable_tags,
            default=[],
            help="Returned items cannot include ANY selected tag (C11 excluded_mask).",
        )

    # Execute live C11 query
    query_error: str | None = None
    outcome: QueryOutcome | None = None
    try:
        outcome = run_dashboard_query(
            ctx,
            mode=mode,
            item_a_slug=item_a_slug,
            item_b_slug=item_b_slug,
            weight_a=weight_a,
            metric_label=metric_label,
            top_k=top_k,
            category_scope=category_scope,
            require_tags=require_tags,
            exclude_tags=exclude_tags,
        )
    except ValueError as exc:
        query_error = str(exc)

    tab1, tab2, tab3 = st.tabs(
        [
            "Flavor Search & Blend",
            "2D Flavor Map",
            "Engine & Benchmarks",
        ]
    )

    # =========================================================================
    # TAB 1 — Flavor Search & Blend
    # =========================================================================
    with tab1:
        if query_error or outcome is None:
            st.error(query_error or "Invalid search configuration.")
        else:
            # KPI Strip
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "C11 Search Time",
                f"{outcome.latency_us:.1f} µs",
                help="Wall-clock time spent inside native C11 vec_blend() + vec_search() via ctypes FFI.",
            )
            pass_pct = 100.0 * outcome.passed_count / outcome.total_count
            c2.metric(
                "Items Passing Filters",
                f"{outcome.passed_count} / {outcome.total_count}",
                f"{pass_pct:.0f}% eligible",
                help="Number of items that cleared the 64-bit bitmask gatekeeper before similarity scoring.",
            )
            c3.metric("Scoring Method", outcome.metric.name.title())
            top_score_str = f"{outcome.hits[0].score:.4f}" if outcome.hits else "—"
            top_name_str = outcome.hits[0].name if outcome.hits else "No matches"
            c4.metric("Best Match", top_score_str, top_name_str)

            # Collapsible 64-Bit Bitmask HUD
            req_hex = format_bitmask_hex(outcome.req_mask)
            exc_hex = format_bitmask_hex(outcome.exc_mask)
            req_bin = format_bitmask_bin(outcome.req_mask)
            exc_bin = format_bitmask_bin(outcome.exc_mask)
            req_list = ", ".join(outcome.req_tags) or "NONE"
            exc_list = ", ".join(outcome.exc_tags) or "NONE"

            with st.expander("Under the Hood: 64-Bit Bitmask & C11 Predicate", expanded=False):
                st.markdown(
                    f"""
                    <div class="hud-box">
                      <div><span class="hud-label">C11 BITWISE GATEKEEPER</span> &nbsp;·&nbsp;
                           <span class="hud-expr">(item_mask &amp; req) == req &amp;&amp; (item_mask &amp; exc) == 0</span></div>
                      <div><span class="hud-req">REQ</span> [{req_list}] &nbsp;=&nbsp; <b>{req_hex}</b> &nbsp;|&nbsp; <code>{req_bin}</code></div>
                      <div><span class="hud-exc">EXC</span> [{exc_list}] &nbsp;=&nbsp; <b>{exc_hex}</b> &nbsp;|&nbsp; <code>{exc_bin}</code></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            col_radar, col_table = st.columns([1.15, 1.0], gap="large")
            with col_radar:
                st.subheader("16-Axis Flavor Profile")
                st.plotly_chart(_build_radar_figure(ctx, outcome), width="stretch")
                st.caption(
                    "More overlap between the shapes means a closer flavor match. "
                    f"Strongest query axes: `{format_top_axes(outcome.query_vector, ctx.catalog.dimensions, limit=4)}`"
                )

            with col_table:
                st.subheader(f"Top {len(outcome.hits)} Matches")
                if not outcome.hits:
                    st.warning("No items matched your current tag filters. Try removing a filter in the sidebar.")
                else:
                    score_col = "L2 Distance" if outcome.metric.name == "EUCLIDEAN" else f"{outcome.metric.name.title()} Score"
                    table_rows = [
                        {
                            "#": h.rank,
                            "Name": h.name,
                            "Category": h.category.title(),
                            score_col: round(h.score, 4),
                            "Region": h.region,
                            "Shared Traits / Compounds": ", ".join(h.shared_tags[:5]) or "—",
                        }
                        for h in outcome.hits
                    ]
                    st.dataframe(table_rows, width="stretch", hide_index=True)

                    with st.expander("Inspect #1 Match Details", expanded=False):
                        top1 = outcome.hits[0]
                        st.markdown(
                            f"**{top1.name}** (`{top1.slug}`) — *{top1.region}*  \n"
                            f"{top1.notes}  \n"
                            f"**64-Bit Mask:** `{format_bitmask_hex(top1.bitmask)}`  \n"
                            f"**All Tags:** `{', '.join(top1.tags)}`"
                        )

    # =========================================================================
    # TAB 2 — 2D Flavor Map (Pure-NumPy SVD/PCA)
    # =========================================================================
    with tab2:
        if query_error or outcome is None:
            st.error(query_error or "Invalid search configuration.")
        else:
            ev1, ev2 = ctx.pca.explained_variance_pct
            st.subheader("2D Flavor Map")
            st.caption(
                f"All {ctx.catalog.count} items flattened from {ctx.catalog.dim} flavor axes into 2D "
                f"({ev1 + ev2:.1f}% variance captured via pure-NumPy PCA)—closer points share more similar flavors; "
                "grey points are excluded by your tag filters."
            )
            st.plotly_chart(_build_galaxy_figure(ctx, outcome), width="stretch")

    # =========================================================================
    # TAB 3 — Engine & Benchmarks
    # =========================================================================
    with tab3:
        telem = get_engine_telemetry(ctx)
        st.subheader("Live C11 Engine & Index Telemetry")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Indexed Items", f"{telem['count']:,}", f"Capacity: {telem['capacity']:,}")
        t2.metric("Vector Dimensions", f"{telem['dim']}D", "Contiguous float32")
        t3.metric(
            "In-RAM Arena Size",
            f"{telem['allocated_ram_bytes']:,} B",
            f"Floats: {telem['float_arena_bytes']:,} B · Masks: {telem['mask_array_bytes']:,} B · Norms: {telem['norms_array_bytes']:,} B",
        )
        t4.metric("Binary Index Size", f"{telem['vbin_file_bytes']:,} B", "24B VCOR header + payload")

        st.code(
            f"C11 shared library : {telem['lib_path']}\n"
            f"Binary index (.vbin): {telem['vbin_path']}",
            language="text",
        )

        st.divider()
        st.subheader("Benchmark Explorer")
        st.caption(BENCHMARK_DATA["environment"])

        use_log = st.toggle("Logarithmic Y-axis (50k All-Metrics Comparison)", value=True)
        st.plotly_chart(_build_benchmark_50k_figure(use_log=use_log), width="stretch")

        col_b1, col_b2 = st.columns(2, gap="large")
        with col_b1:
            st.plotly_chart(_build_filtered_scaling_figure(), width="stretch")
        with col_b2:
            st.plotly_chart(_build_simd_figure(), width="stretch")


if __name__ == "__main__":
    main()
