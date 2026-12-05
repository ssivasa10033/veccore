#!/usr/bin/env python3
"""Interactive & one-shot CLI for the VecCore Cuisine & Flavor Profiles engine."""

from __future__ import annotations

import argparse
import difflib
import json
import shlex
import sys
from pathlib import Path
from typing import Any, TextIO

PYTHON_DIR = Path(__file__).resolve().parent
REPO_ROOT = PYTHON_DIR.parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from veccore import Metric, VecStore  # noqa: E402

DEFAULT_VBIN = REPO_ROOT / "data" / "flavors.vbin"
DEFAULT_META = REPO_ROOT / "data" / "flavors.meta.json"

_METRIC_MAP: dict[str, Metric] = {
    "cosine": Metric.COSINE,
    "cos": Metric.COSINE,
    "euclidean": Metric.EUCLIDEAN,
    "l2": Metric.EUCLIDEAN,
    "dot": Metric.DOT,
}

_HELP_TEXT = """\
VecCore Flavor Profiles CLI — Commands:
  search <item> [--top-k N] [--metric cosine|euclidean|dot]
                [--require TAG,...] [--exclude TAG,...]
                [--only ingredients|cuisines|all] [--include-self]
      Find nearest neighbors in 16-D flavor space with 64-bit bitmask pre-filtering.

  blend <item_a> <item_b> [--weight W] [--top-k N] [--metric cosine|euclidean|dot]
                [--require TAG,...] [--exclude TAG,...] [--include-cuisines]
      Compute a C-accelerated convex fusion vector (weight*A + (1-weight)*B)
      and discover bridge ingredients between two cuisines or ingredients.

  filter [--require TAG,...] [--exclude TAG,...] [--limit N]
      Inspect items matching a 64-bit required/excluded bitmask query.

  info <item>
      Inspect an item's 16-D flavor profile, active tags, and 64-bit hex bitmask.

  list [--category cuisine|ingredient] [--tag TAG]
      List indexed cuisines and ingredients.

  tags
      Show all 64-bit sensory, aromatic compound, and dietary/allergen flags.

  help | quit | exit

Examples:
  blend sri_lankan_tamil brazilian --top-k 5
  blend sri_lankan_tamil brazilian --exclude CONTAINS_NUTS --top-k 5
  search curry_leaf --require VEGAN,AROMATIC --exclude ALLIUM --top-k 5
  search turmeric --metric euclidean --top-k 5
  info sri_lankan_tamil
"""


class CLIError(Exception):
    """User-facing CLI input or argument error."""


class _NoExitArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises CLIError instead of calling sys.exit()."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise CLIError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if message:
            raise CLIError(message.strip())
        raise CLIError("")


class FlavorCatalog:
    """In-memory metadata index accompanying `data/flavors.vbin`."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self.name: str = str(meta.get("name", "VecCore Flavor Catalog"))
        self.dim: int = int(meta["dim"])
        self.count: int = int(meta["count"])
        self.dimensions: list[str] = list(meta["dimensions"])
        self.bitmask_flags: dict[str, int] = {
            str(k): int(v) for k, v in meta["bitmask_flags"].items()
        }
        self.flag_groups: dict[str, list[str]] = {
            str(k): list(v) for k, v in meta.get("flag_groups", {}).items()
        }
        self.items: list[dict[str, Any]] = list(meta["items"])
        self.by_index: dict[int, dict[str, Any]] = {
            int(item["index"]): item for item in self.items
        }
        self.by_id: dict[str, dict[str, Any]] = {
            str(item["id"]).lower(): item for item in self.items
        }
        self.by_name: dict[str, dict[str, Any]] = {
            str(item["name"]).lower(): item for item in self.items
        }

    @classmethod
    def load(cls, path: Path) -> FlavorCatalog:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(raw)

    def resolve_item(self, query: str) -> dict[str, Any]:
        key = query.strip().lower()
        if key in self.by_id:
            return self.by_id[key]
        if key in self.by_name:
            return self.by_name[key]

        candidates = list(self.by_id.keys())
        close = difflib.get_close_matches(key, candidates, n=3, cutoff=0.45)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise CLIError(f"Unknown item {query!r}.{hint} Run 'list' to see valid IDs.")

    def parse_tags(self, raw_values: list[str] | None) -> tuple[int, list[str]]:
        if not raw_values:
            return 0, []

        mask = 0
        resolved: list[str] = []
        valid_flags = list(self.bitmask_flags.keys())
        for chunk in raw_values:
            for part in chunk.split(","):
                tag = part.strip().upper()
                if not tag:
                    continue
                if tag not in self.bitmask_flags:
                    close = difflib.get_close_matches(tag, valid_flags, n=3, cutoff=0.5)
                    hint = f" Did you mean: {', '.join(close)}?" if close else ""
                    raise CLIError(f"Unknown tag {tag!r}.{hint} Run 'tags' to list flags.")
                mask |= 1 << self.bitmask_flags[tag]
                if tag not in resolved:
                    resolved.append(tag)
        return mask, resolved

    def resolve_metric(self, metric_name: str) -> Metric:
        key = metric_name.strip().lower()
        if key not in _METRIC_MAP:
            raise CLIError(
                f"Unknown metric {metric_name!r}. Choose from: cosine, euclidean, dot."
            )
        return _METRIC_MAP[key]


def _render_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    lines = [
        fmt_row(headers),
        "  ".join("-" * w for w in widths),
    ]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def _format_top_axes(vector: list[float], dimensions: list[str], limit: int = 4) -> str:
    ranked = sorted(zip(dimensions, vector), key=lambda pair: pair[1], reverse=True)
    return ", ".join(f"{axis}={val:.2f}" for axis, val in ranked[:limit])


def _interesting_tags(item: dict[str, Any], max_tags: int = 5) -> str:
    skip = {"CUISINE", "INGREDIENT", "VEGAN", "GLUTEN_FREE"}
    chosen = [t for t in item["tags"] if t not in skip]
    if not chosen:
        chosen = list(item["tags"])
    suffix = " ..." if len(chosen) > max_tags else ""
    return ", ".join(chosen[:max_tags]) + suffix


class FlavorCLI:
    """Command dispatcher connecting `VecStore` (C FFI) and `FlavorCatalog`."""

    def __init__(
        self,
        store: Any,
        catalog: FlavorCatalog,
        out: TextIO | None = None,
    ) -> None:
        self.store = store
        self.catalog = catalog
        self.out: TextIO = out if out is not None else sys.stdout

    def _writeln(self, text: str = "") -> None:
        self.out.write(text + "\n")

    def execute_tokens(self, tokens: list[str]) -> bool:
        """Execute one parsed command. Returns False when the user requests exit."""
        if not tokens:
            return True

        cmd = tokens[0].lower()
        rest = tokens[1:]

        if cmd in ("quit", "exit", "q"):
            return False
        if cmd in ("help", "?"):
            self._writeln(_HELP_TEXT.rstrip())
            return True
        if cmd == "list":
            self._cmd_list(rest)
            return True
        if cmd == "tags":
            self._cmd_tags(rest)
            return True
        if cmd == "info":
            self._cmd_info(rest)
            return True
        if cmd == "filter":
            self._cmd_filter(rest)
            return True
        if cmd == "search":
            self._cmd_search(rest)
            return True
        if cmd == "blend":
            self._cmd_blend(rest)
            return True

        raise CLIError(f"Unknown command {cmd!r}. Type 'help' to see available commands.")

    def _cmd_list(self, args: list[str]) -> None:
        parser = _NoExitArgumentParser(prog="list", add_help=False)
        parser.add_argument("--category", choices=("cuisine", "ingredient"), default=None)
        parser.add_argument("--tag", action="append", default=None)
        ns = parser.parse_args(args)

        req_mask, _ = self.catalog.parse_tags(ns.tag)
        filtered = [
            item
            for item in self.catalog.items
            if (ns.category is None or item["category"] == ns.category)
            and ((item["bitmask"] & req_mask) == req_mask)
        ]

        if not filtered:
            self._writeln("No matching items found.")
            return

        cuisines = [i for i in filtered if i["category"] == "cuisine"]
        ingredients = [i for i in filtered if i["category"] == "ingredient"]

        if cuisines:
            self._writeln(f"Cuisines ({len(cuisines)}):")
            self._writeln("  " + ", ".join(item["id"] for item in cuisines))
        if ingredients:
            if cuisines:
                self._writeln("")
            self._writeln(f"Ingredients ({len(ingredients)}):")
            self._writeln("  " + ", ".join(item["id"] for item in ingredients))

    def _cmd_tags(self, args: list[str]) -> None:
        if args:
            raise CLIError("Usage: tags")

        if self.catalog.flag_groups:
            for group_name, flags in self.catalog.flag_groups.items():
                title = group_name.replace("_", " ").title()
                rows = [
                    [flag, str(self.catalog.bitmask_flags[flag]), f"0x{1 << self.catalog.bitmask_flags[flag]:016x}"]
                    for flag in flags
                    if flag in self.catalog.bitmask_flags
                ]
                self._writeln(f"[{title}]")
                self._writeln(_render_table(["Flag", "Bit", "Hex Mask"], rows))
                self._writeln("")
        else:
            rows = [
                [flag, str(bit), f"0x{1 << bit:016x}"]
                for flag, bit in sorted(self.catalog.bitmask_flags.items(), key=lambda kv: kv[1])
            ]
            self._writeln(_render_table(["Flag", "Bit", "Hex Mask"], rows))

    def _cmd_info(self, args: list[str]) -> None:
        parser = _NoExitArgumentParser(prog="info", add_help=False)
        parser.add_argument("item")
        ns = parser.parse_args(args)

        item = self.catalog.resolve_item(ns.item)
        vec = self.store.get_vector(item["index"])
        c_mask = self.store.get_mask(item["index"])

        self._writeln(f"{item['name']} ({item['id']})  [{item['category'].upper()} | {item['region']}]")
        if item["notes"]:
            self._writeln(f"Notes  : {item['notes']}")
        self._writeln(f"Bitmask: 0x{c_mask:016x} ({len(item['tags'])} flags)")
        self._writeln(f"Tags   : {', '.join(item['tags'])}")
        self._writeln("")
        self._writeln("16-D Flavor Profile:")
        bar_width = 24
        for axis, val in zip(self.catalog.dimensions, vec):
            filled = max(0, min(bar_width, int(round(val * bar_width))))
            bar = "#" * filled + "." * (bar_width - filled)
            self._writeln(f"  {axis:<16s} [{bar}] {val:.2f}")

    def _cmd_filter(self, args: list[str]) -> None:
        parser = _NoExitArgumentParser(prog="filter", add_help=False)
        parser.add_argument("--require", action="append", default=None)
        parser.add_argument("--exclude", action="append", default=None)
        parser.add_argument("--limit", type=int, default=20)
        ns = parser.parse_args(args)

        if ns.limit <= 0:
            raise CLIError("--limit must be a positive integer.")

        req_mask, req_tags = self.catalog.parse_tags(ns.require)
        exc_mask, exc_tags = self.catalog.parse_tags(ns.exclude)
        if (req_mask & exc_mask) != 0:
            raise CLIError("Contradictory masks: a tag appears in both --require and --exclude.")

        matches = [
            item
            for item in self.catalog.items
            if (item["bitmask"] & req_mask) == req_mask and (item["bitmask"] & exc_mask) == 0
        ]
        self._writeln(
            f"Filter: require=[{', '.join(req_tags) or 'NONE'}] (0x{req_mask:x}) | "
            f"exclude=[{', '.join(exc_tags) or 'NONE'}] (0x{exc_mask:x}) -> {len(matches)} matches"
        )
        if not matches:
            return

        rows = [
            [str(item["index"]), item["id"], item["name"], item["category"], _interesting_tags(item)]
            for item in matches[: ns.limit]
        ]
        self._writeln(_render_table(["ID", "Slug", "Name", "Category", "Key Tags"], rows))
        if len(matches) > ns.limit:
            self._writeln(f"... ({len(matches) - ns.limit} more; pass --limit to show more)")

    def _cmd_search(self, args: list[str]) -> None:
        parser = _NoExitArgumentParser(prog="search", add_help=False)
        parser.add_argument("item")
        parser.add_argument("--top-k", "-k", type=int, default=5)
        parser.add_argument("--metric", "-m", default="cosine")
        parser.add_argument("--require", "-r", action="append", default=None)
        parser.add_argument("--exclude", "-x", action="append", default=None)
        parser.add_argument(
            "--only",
            choices=("all", "ingredients", "cuisines"),
            default="all",
        )
        parser.add_argument("--include-self", action="store_true")
        ns = parser.parse_args(args)

        if ns.top_k <= 0:
            raise CLIError("--top-k must be a positive integer.")

        item = self.catalog.resolve_item(ns.item)
        metric = self.catalog.resolve_metric(ns.metric)
        req_mask, req_tags = self.catalog.parse_tags(ns.require)
        exc_mask, exc_tags = self.catalog.parse_tags(ns.exclude)

        if ns.only == "ingredients":
            req_mask |= 1 << self.catalog.bitmask_flags["INGREDIENT"]
            if "INGREDIENT" not in req_tags:
                req_tags.append("INGREDIENT")
        elif ns.only == "cuisines":
            req_mask |= 1 << self.catalog.bitmask_flags["CUISINE"]
            if "CUISINE" not in req_tags:
                req_tags.append("CUISINE")

        if (req_mask & exc_mask) != 0:
            raise CLIError("Contradictory masks: a tag appears in both --require and --exclude.")

        query_vec = self.store.get_vector(item["index"])
        fetch_k = ns.top_k if ns.include_self else ns.top_k + 1
        raw_hits = self.store.search(
            query_vec,
            top_k=fetch_k,
            metric=metric,
            required_mask=req_mask,
            excluded_mask=exc_mask,
        )

        hits = (
            raw_hits
            if ns.include_self
            else [h for h in raw_hits if h.id != item["index"]][: ns.top_k]
        )

        score_label = "L2 Dist" if metric == Metric.EUCLIDEAN else f"{metric.name.title()} Score"
        self._writeln(
            f"Search: {item['name']} ({item['id']}) | metric={metric.name.lower()} | "
            f"require=[{', '.join(req_tags) or 'NONE'}] | exclude=[{', '.join(exc_tags) or 'NONE'}]"
        )
        if not hits:
            self._writeln("No matching vectors found for the given bitmask constraints.")
            return

        rows = []
        for rank, hit in enumerate(hits, start=1):
            meta = self.catalog.by_index[hit.id]
            rows.append(
                [
                    str(rank),
                    meta["id"],
                    meta["name"],
                    meta["category"],
                    f"{hit.score:.4f}",
                    _interesting_tags(meta),
                ]
            )
        self._writeln(_render_table(["#", "Slug", "Name", "Category", score_label, "Key Tags"], rows))

    def _cmd_blend(self, args: list[str]) -> None:
        parser = _NoExitArgumentParser(prog="blend", add_help=False)
        parser.add_argument("item_a")
        parser.add_argument("item_b")
        parser.add_argument("--weight", "-w", type=float, default=0.5)
        parser.add_argument("--top-k", "-k", type=int, default=5)
        parser.add_argument("--metric", "-m", default="cosine")
        parser.add_argument("--require", "-r", action="append", default=None)
        parser.add_argument("--exclude", "-x", action="append", default=None)
        parser.add_argument("--include-cuisines", action="store_true")
        ns = parser.parse_args(args)

        if ns.top_k <= 0:
            raise CLIError("--top-k must be a positive integer.")

        item_a = self.catalog.resolve_item(ns.item_a)
        item_b = self.catalog.resolve_item(ns.item_b)
        metric = self.catalog.resolve_metric(ns.metric)
        req_mask, req_tags = self.catalog.parse_tags(ns.require)
        exc_mask, exc_tags = self.catalog.parse_tags(ns.exclude)

        if not ns.include_cuisines:
            req_mask |= 1 << self.catalog.bitmask_flags["INGREDIENT"]
            if "INGREDIENT" not in req_tags:
                req_tags.append("INGREDIENT")

        if (req_mask & exc_mask) != 0:
            raise CLIError("Contradictory masks: a tag appears in both --require and --exclude.")

        try:
            blended_vec = self.store.blend(item_a["index"], item_b["index"], weight_a=ns.weight)
        except (ValueError, TypeError) as exc:
            raise CLIError(str(exc)) from exc

        source_ids = {item_a["index"], item_b["index"]}
        raw_hits = self.store.search(
            blended_vec,
            top_k=ns.top_k + len(source_ids),
            metric=metric,
            required_mask=req_mask,
            excluded_mask=exc_mask,
        )
        hits = [h for h in raw_hits if h.id not in source_ids][: ns.top_k]

        pct_a = int(round(ns.weight * 100))
        pct_b = 100 - pct_a
        score_label = "L2 Dist" if metric == Metric.EUCLIDEAN else f"{metric.name.title()} Score"
        self._writeln(
            f"Fusion Blend: {pct_a}% {item_a['name']} + {pct_b}% {item_b['name']} "
            f"| metric={metric.name.lower()}"
        )
        self._writeln(f"Dominant Axes: {_format_top_axes(blended_vec, self.catalog.dimensions)}")
        self._writeln(
            f"Filters      : require=[{', '.join(req_tags) or 'NONE'}] | "
            f"exclude=[{', '.join(exc_tags) or 'NONE'}]"
        )

        if not hits:
            self._writeln("No bridge matches found for the given bitmask constraints.")
            return

        rows = []
        for rank, hit in enumerate(hits, start=1):
            meta = self.catalog.by_index[hit.id]
            rows.append(
                [
                    str(rank),
                    meta["id"],
                    meta["name"],
                    meta["category"],
                    f"{hit.score:.4f}",
                    _interesting_tags(meta),
                ]
            )
        self._writeln(_render_table(["#", "Slug", "Name", "Category", score_label, "Key Tags"], rows))


def _run_repl(cli: FlavorCLI, out: TextIO) -> int:
    out.write(
        f"VecCore Flavor Profiles CLI — Loaded {cli.store.count} vectors "
        f"({cli.store.dim}D) in C11 engine.\n"
        "Type 'help' for commands, 'blend sri_lankan_tamil brazilian' to try fusion search, "
        "or 'quit' to exit.\n\n"
    )
    out.flush()
    while True:
        try:
            line = input("veccore> ")
        except EOFError:
            out.write("\n")
            return 0
        except KeyboardInterrupt:
            out.write("\n")
            return 0

        stripped = line.strip()
        if not stripped:
            continue
        try:
            tokens = shlex.split(stripped)
            keep_going = cli.execute_tokens(tokens)
        except (CLIError, ValueError) as exc:
            out.write(f"Error: {exc}\n")
            out.flush()
            continue

        out.flush()
        if not keep_going:
            return 0


def main(
    argv: list[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr

    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="VecCore Cuisine & Flavor Profiles interactive and one-shot CLI.",
        add_help=True,
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_VBIN,
        help=f"Path to compiled .vbin index (default: {DEFAULT_VBIN})",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META,
        help=f"Path to sidecar .meta.json file (default: {DEFAULT_META})",
    )
    parser.add_argument(
        "--lib-path",
        type=Path,
        default=None,
        help="Optional explicit path to libveccore shared library.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Optional one-shot subcommand (e.g., blend sri_lankan_tamil brazilian --top-k 5).",
    )
    ns = parser.parse_args(argv)

    if not ns.db.is_file() or not ns.meta.is_file():
        stderr.write(
            f"Error: Flavor database files not found ({ns.db}, {ns.meta}).\n"
            "Run `python scripts/build_flavor_db.py` first.\n"
        )
        return 1

    catalog = FlavorCatalog.load(ns.meta)

    try:
        with VecStore.load(ns.db, lib_path=ns.lib_path) as store:
            if store.count != catalog.count or store.dim != catalog.dim:
                stderr.write(
                    f"Error: .vbin ({store.count}x{store.dim}) does not match "
                    f"metadata ({catalog.count}x{catalog.dim}). Rebuild with build_flavor_db.py.\n"
                )
                return 1

            cli = FlavorCLI(store, catalog, out=stdout)
            if ns.command:
                try:
                    cli.execute_tokens(ns.command)
                    return 0
                except CLIError as exc:
                    stderr.write(f"Error: {exc}\n")
                    return 2

            return _run_repl(cli, stdout)
    except FileNotFoundError as exc:
        stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
