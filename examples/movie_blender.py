#!/usr/bin/env python3
"""Zero-dependency VecCore example: Movie Recommendation Blender.

Demonstrates domain-agnostic dense vector blending (`VecStore.blend`) and
64-bit bitmask filtering (`VecStore.search`) on an 8-D "Film DNA" space.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from veccore import Metric, VecStore  # noqa: E402

AXES = (
    "sci_fi",
    "action",
    "cerebral",
    "emotional",
    "humor",
    "dark_gritty",
    "visual_spectacle",
    "suspense",
)

FLAGS: dict[str, int] = {
    "SCIFI": 0,
    "ACTION": 1,
    "THRILLER": 2,
    "DRAMA": 3,
    "COMEDY": 4,
    "HORROR": 5,
    "ANIMATED": 6,
    "FAMILY_FRIENDLY": 7,
    "MIND_BENDING": 32,  # High 64-bit flag
    "CLASSIC": 33,
}

MOVIES: list[dict[str, Any]] = [
    {
        "id": "interstellar",
        "title": "Interstellar",
        "vec": [0.96, 0.45, 0.88, 0.94, 0.18, 0.35, 0.98, 0.78],
        "tags": ["SCIFI", "DRAMA", "MIND_BENDING"],
    },
    {
        "id": "blade_runner_2049",
        "title": "Blade Runner 2049",
        "vec": [0.95, 0.52, 0.90, 0.68, 0.08, 0.86, 0.98, 0.74],
        "tags": ["SCIFI", "DRAMA", "THRILLER", "MIND_BENDING"],
    },
    {
        "id": "arrival",
        "title": "Arrival",
        "vec": [0.92, 0.15, 0.96, 0.92, 0.10, 0.30, 0.82, 0.70],
        "tags": ["SCIFI", "DRAMA", "MIND_BENDING"],
    },
    {
        "id": "the_matrix",
        "title": "The Matrix",
        "vec": [0.94, 0.95, 0.86, 0.38, 0.18, 0.78, 0.92, 0.82],
        "tags": ["SCIFI", "ACTION", "MIND_BENDING", "CLASSIC"],
    },
    {
        "id": "inception",
        "title": "Inception",
        "vec": [0.85, 0.84, 0.94, 0.65, 0.16, 0.58, 0.94, 0.90],
        "tags": ["SCIFI", "ACTION", "THRILLER", "MIND_BENDING"],
    },
    {
        "id": "dune",
        "title": "Dune",
        "vec": [0.95, 0.72, 0.74, 0.58, 0.10, 0.62, 0.99, 0.76],
        "tags": ["SCIFI", "ACTION", "DRAMA"],
    },
    {
        "id": "ex_machina",
        "title": "Ex Machina",
        "vec": [0.90, 0.18, 0.95, 0.45, 0.15, 0.76, 0.75, 0.88],
        "tags": ["SCIFI", "THRILLER", "MIND_BENDING"],
    },
    {
        "id": "alien",
        "title": "Alien",
        "vec": [0.92, 0.58, 0.55, 0.25, 0.05, 0.96, 0.86, 0.98],
        "tags": ["SCIFI", "HORROR", "THRILLER", "CLASSIC"],
    },
    {
        "id": "event_horizon",
        "title": "Event Horizon",
        "vec": [0.90, 0.45, 0.52, 0.22, 0.05, 0.98, 0.78, 0.95],
        "tags": ["SCIFI", "HORROR", "THRILLER"],
    },
    {
        "id": "the_martian",
        "title": "The Martian",
        "vec": [0.88, 0.35, 0.76, 0.68, 0.74, 0.15, 0.84, 0.65],
        "tags": ["SCIFI", "DRAMA", "COMEDY"],
    },
    {
        "id": "wall_e",
        "title": "WALL-E",
        "vec": [0.86, 0.28, 0.62, 0.92, 0.78, 0.12, 0.90, 0.32],
        "tags": ["SCIFI", "ANIMATED", "FAMILY_FRIENDLY", "COMEDY"],
    },
    {
        "id": "spider_verse",
        "title": "Spider-Man: Into the Spider-Verse",
        "vec": [0.76, 0.88, 0.64, 0.82, 0.82, 0.25, 0.99, 0.60],
        "tags": ["SCIFI", "ACTION", "ANIMATED", "FAMILY_FRIENDLY", "COMEDY"],
    },
    {
        "id": "mad_max_fury_road",
        "title": "Mad Max: Fury Road",
        "vec": [0.52, 0.99, 0.38, 0.42, 0.18, 0.88, 0.96, 0.86],
        "tags": ["ACTION", "THRILLER"],
    },
    {
        "id": "parasite",
        "title": "Parasite",
        "vec": [0.05, 0.25, 0.88, 0.74, 0.66, 0.78, 0.72, 0.92],
        "tags": ["DRAMA", "THRILLER", "COMEDY"],
    },
    {
        "id": "spirited_away",
        "title": "Spirited Away",
        "vec": [0.22, 0.30, 0.72, 0.94, 0.55, 0.22, 0.96, 0.48],
        "tags": ["ANIMATED", "FAMILY_FRIENDLY", "DRAMA", "CLASSIC"],
    },
    {
        "id": "grand_budapest",
        "title": "The Grand Budapest Hotel",
        "vec": [0.04, 0.32, 0.68, 0.64, 0.95, 0.18, 0.92, 0.45],
        "tags": ["COMEDY", "DRAMA"],
    },
]

_METRIC_MAP = {
    "cosine": Metric.COSINE,
    "euclidean": Metric.EUCLIDEAN,
    "dot": Metric.DOT,
}


def pack_mask(tags: list[str]) -> int:
    mask = 0
    for tag in tags:
        key = tag.strip().upper()
        if not key:
            continue
        if key not in FLAGS:
            raise SystemExit(f"Unknown tag {key!r}. Valid tags: {', '.join(FLAGS)}")
        mask |= 1 << FLAGS[key]
    return mask


def parse_tag_list(raw: str | None) -> tuple[int, list[str]]:
    if not raw:
        return 0, []
    tags = [t.strip().upper() for t in raw.split(",") if t.strip()]
    return pack_mask(tags), tags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blend two movies via VecCore C11 FFI.")
    parser.add_argument("--movie-a", default="interstellar", help="First movie slug")
    parser.add_argument("--movie-b", default="blade_runner_2049", help="Second movie slug")
    parser.add_argument("--weight", type=float, default=0.5, help="Blend weight for movie A [0, 1]")
    parser.add_argument("--require", default="SCIFI", help="Comma-separated required tags")
    parser.add_argument("--exclude", default="HORROR", help="Comma-separated excluded tags")
    parser.add_argument("--top-k", type=int, default=5, help="Number of bridge movies to return")
    parser.add_argument("--metric", choices=("cosine", "euclidean", "dot"), default="cosine")
    args = parser.parse_args(argv)

    by_id = {m["id"]: idx for idx, m in enumerate(MOVIES)}
    for slug in (args.movie_a, args.movie_b):
        if slug not in by_id:
            raise SystemExit(f"Unknown movie {slug!r}. Available: {', '.join(by_id)}")

    req_mask, req_tags = parse_tag_list(args.require)
    exc_mask, exc_tags = parse_tag_list(args.exclude)
    metric = _METRIC_MAP[args.metric]

    with VecStore(dim=len(AXES), capacity=len(MOVIES)) as store:
        for movie in MOVIES:
            store.add(movie["vec"], bitmask=pack_mask(movie["tags"]))

        id_a, id_b = by_id[args.movie_a], by_id[args.movie_b]
        blended = store.blend(id_a, id_b, weight_a=args.weight)
        raw_hits = store.search(
            blended,
            top_k=args.top_k + 2,
            metric=metric,
            required_mask=req_mask,
            excluded_mask=exc_mask,
        )
        hits = [h for h in raw_hits if h.id not in (id_a, id_b)][: args.top_k]

    top_axes = sorted(zip(AXES, blended), key=lambda kv: kv[1], reverse=True)[:4]
    pct_a = int(round(args.weight * 100))
    print(
        f"Movie Blend: {pct_a}% {MOVIES[id_a]['title']} + {100 - pct_a}% {MOVIES[id_b]['title']} "
        f"| metric={args.metric}"
    )
    print("Dominant Film DNA: " + ", ".join(f"{k}={v:.2f}" for k, v in top_axes))
    print(
        f"Bitmask Filter   : require=[{', '.join(req_tags) or 'NONE'}] (0x{req_mask:x}) | "
        f"exclude=[{', '.join(exc_tags) or 'NONE'}] (0x{exc_mask:x})\n"
    )
    print(f"{'#':<3} {'Title':<36} {'Score':>8}  Tags")
    print(f"{'-'*3} {'-'*36} {'-'*8}  {'-'*32}")
    for rank, hit in enumerate(hits, start=1):
        m = MOVIES[hit.id]
        print(f"{rank:<3} {m['title']:<36} {hit.score:8.4f}  {', '.join(m['tags'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
