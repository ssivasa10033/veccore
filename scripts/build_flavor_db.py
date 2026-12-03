#!/usr/bin/env python3
"""Compile human-readable Cuisine & Flavor JSON profiles into VecCore `.vbin` format.

Produces:
  1. `<output-bin>`  (.vbin v1 binary file matching `src/veccore.c` exactly)
  2. `<output-meta>` (sidecar JSON mapping vector IDs 0..N-1 to names, tags, and bitmasks)

Binary layout (little-endian, 24-byte header):
  [0..3]   4B  magic   : b"VCOR"
  [4..7]   4B  version : uint32 (1)
  [8..15]  8B  dim     : uint64 (> 0)
  [16..23] 8B  count   : uint64 (>= 0)
  followed by `count * dim` IEEE-754 float32 values and `count` uint64 bitmasks.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

VBIN_MAGIC = b"VCOR"
VBIN_VERSION = 1
VBIN_HEADER_FMT = "<4sIQQ"
VBIN_HEADER_SIZE = struct.calcsize(VBIN_HEADER_FMT)
VALID_CATEGORIES = frozenset({"cuisine", "ingredient"})

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "flavors.json"
DEFAULT_OUTPUT_BIN = REPO_ROOT / "data" / "flavors.vbin"
DEFAULT_OUTPUT_META = REPO_ROOT / "data" / "flavors.meta.json"


class DatasetValidationError(ValueError):
    """Raised when the input flavor dataset fails schema or value validation."""


def compute_bitmask(tags: list[str], flag_map: dict[str, int]) -> int:
    """Pack a list of named tags into a 64-bit unsigned integer bitmask."""
    mask = 0
    for tag in tags:
        if tag not in flag_map:
            raise DatasetValidationError(f"Unknown bitmask tag: {tag!r}")
        bit = flag_map[tag]
        mask |= 1 << bit
    return mask


def load_and_validate_dataset(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate dataset schema, vector dimensions, bitmask registry, and item entries."""
    if not isinstance(raw, dict):
        raise DatasetValidationError("Dataset root must be a JSON object")

    dimensions = raw.get("dimensions")
    if (
        not isinstance(dimensions, list)
        or len(dimensions) == 0
        or not all(isinstance(d, str) and d.strip() for d in dimensions)
    ):
        raise DatasetValidationError("'dimensions' must be a non-empty list of strings")
    if len(set(dimensions)) != len(dimensions):
        raise DatasetValidationError("'dimensions' contains duplicate axis names")
    dim = len(dimensions)

    bitmask_flags = raw.get("bitmask_flags")
    if not isinstance(bitmask_flags, dict) or len(bitmask_flags) == 0:
        raise DatasetValidationError("'bitmask_flags' must be a non-empty object")

    seen_bits: dict[int, str] = {}
    validated_flags: dict[str, int] = {}
    for flag_name, bit in bitmask_flags.items():
        if not isinstance(flag_name, str) or not flag_name.strip():
            raise DatasetValidationError(f"Invalid flag name: {flag_name!r}")
        if isinstance(bit, bool) or not isinstance(bit, int):
            raise DatasetValidationError(
                f"Bit position for flag {flag_name!r} must be an int, got {type(bit).__name__}"
            )
        if bit < 0 or bit > 63:
            raise DatasetValidationError(
                f"Bit position for flag {flag_name!r} must be in [0, 63], got {bit}"
            )
        if bit in seen_bits:
            raise DatasetValidationError(
                f"Bit position {bit} collision between {seen_bits[bit]!r} and {flag_name!r}"
            )
        seen_bits[bit] = flag_name
        validated_flags[flag_name] = bit

    for required_cat_flag in ("CUISINE", "INGREDIENT"):
        if required_cat_flag not in validated_flags:
            raise DatasetValidationError(
                f"'bitmask_flags' must define category flag {required_cat_flag!r}"
            )

    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        raise DatasetValidationError("'items' must be a non-empty list")

    seen_ids: set[str] = set()
    validated_items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise DatasetValidationError(f"Item at index {idx} must be a JSON object")

        slug = entry.get("id")
        if not isinstance(slug, str) or not slug.strip() or " " in slug:
            raise DatasetValidationError(
                f"Item at index {idx} has invalid slug 'id': {slug!r}"
            )
        if slug in seen_ids:
            raise DatasetValidationError(f"Duplicate item id: {slug!r}")
        seen_ids.add(slug)

        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DatasetValidationError(f"Item {slug!r} must have a non-empty 'name'")

        category = entry.get("category")
        if category not in VALID_CATEGORIES:
            raise DatasetValidationError(
                f"Item {slug!r} has invalid category {category!r} "
                f"(expected one of {sorted(VALID_CATEGORIES)})"
            )

        vector = entry.get("vector")
        if not isinstance(vector, list) or len(vector) != dim:
            got_len = len(vector) if isinstance(vector, list) else type(vector).__name__
            raise DatasetValidationError(
                f"Item {slug!r} vector length mismatch: expected {dim}, got {got_len}"
            )

        floats: list[float] = []
        for axis_idx, val in enumerate(vector):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise DatasetValidationError(
                    f"Item {slug!r} vector[{axis_idx}] must be numeric, got {val!r}"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise DatasetValidationError(
                    f"Item {slug!r} vector[{axis_idx}] must be finite, got {val!r}"
                )
            floats.append(fval)

        raw_tags = entry.get("tags", [])
        if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
            raise DatasetValidationError(f"Item {slug!r} 'tags' must be a list of strings")

        # Guarantee the category bit flag is always included cleanly without duplicates.
        category_flag = category.upper()
        ordered_tags: list[str] = []
        for t in [category_flag, *raw_tags]:
            if t not in validated_flags:
                raise DatasetValidationError(
                    f"Item {slug!r} references unknown bitmask tag {t!r}"
                )
            if t not in ordered_tags:
                ordered_tags.append(t)

        bitmask = compute_bitmask(ordered_tags, validated_flags)

        validated_items.append(
            {
                "index": idx,
                "id": slug,
                "name": name,
                "category": category,
                "region": str(entry.get("region", "")),
                "notes": str(entry.get("notes", "")),
                "vector": floats,
                "tags": ordered_tags,
                "bitmask": bitmask,
                "bitmask_hex": f"0x{bitmask:016x}",
            }
        )

    flag_groups = raw.get("flag_groups", {})
    if flag_groups and not isinstance(flag_groups, dict):
        raise DatasetValidationError("'flag_groups' must be an object when present")

    return {
        "schema_version": VBIN_VERSION,
        "name": str(raw.get("name", "VecCore Dataset")),
        "description": str(raw.get("description", "")),
        "dim": dim,
        "count": len(validated_items),
        "dimensions": dimensions,
        "bitmask_flags": validated_flags,
        "flag_groups": flag_groups,
        "items": validated_items,
    }


def write_vbin(path: Path, dim: int, vectors: list[list[float]], masks: list[int]) -> int:
    """Serialize vectors and uint64 bitmasks to `.vbin` v1 format. Returns bytes written."""
    count = len(vectors)
    if count != len(masks):
        raise ValueError(f"Vector count ({count}) != mask count ({len(masks)})")

    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(VBIN_HEADER_FMT, VBIN_MAGIC, VBIN_VERSION, dim, count)

    flat_floats: list[float] = []
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"Expected vector of length {dim}, got {len(vec)}")
        flat_floats.extend(vec)

    float_bytes = struct.pack(f"<{len(flat_floats)}f", *flat_floats) if flat_floats else b""
    mask_bytes = struct.pack(f"<{count}Q", *masks) if count else b""

    payload = header + float_bytes + mask_bytes
    path.write_bytes(payload)
    return len(payload)


def verify_with_c_engine(
    vbin_path: Path,
    dataset: dict[str, Any],
    lib_path: Path | None = None,
) -> None:
    """Load the compiled `.vbin` through `VecStore.load()` and verify bit-exact parity."""
    python_dir = REPO_ROOT / "python"
    if str(python_dir) not in sys.path:
        sys.path.insert(0, str(python_dir))

    from veccore import VecStore  # noqa: PLC0415

    with VecStore.load(vbin_path, lib_path=lib_path) as store:
        if store.dim != dataset["dim"]:
            raise AssertionError(f"dim mismatch: C={store.dim}, expected={dataset['dim']}")
        if store.count != dataset["count"]:
            raise AssertionError(
                f"count mismatch: C={store.count}, expected={dataset['count']}"
            )
        for item in dataset["items"]:
            idx = item["index"]
            c_vec = store.get_vector(idx)
            c_mask = store.get_mask(idx)
            if c_mask != item["bitmask"]:
                raise AssertionError(
                    f"mask mismatch at id={idx} ({item['id']}): C={c_mask:#x} != {item['bitmask']:#x}"
                )
            expected_f32 = struct.unpack(
                f"<{dataset['dim']}f",
                struct.pack(f"<{dataset['dim']}f", *item["vector"]),
            )
            if tuple(c_vec) != expected_f32:
                raise AssertionError(f"vector mismatch at id={idx} ({item['id']})")


def build_flavor_db(
    input_path: Path = DEFAULT_INPUT,
    output_bin: Path = DEFAULT_OUTPUT_BIN,
    output_meta: Path = DEFAULT_OUTPUT_META,
    *,
    verify: bool = False,
    lib_path: Path | None = None,
) -> dict[str, Any]:
    """Validate `input_path` and compile `.vbin` binary index + `.meta.json` sidecar."""
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    dataset = load_and_validate_dataset(raw)

    vectors = [item["vector"] for item in dataset["items"]]
    masks = [item["bitmask"] for item in dataset["items"]]
    bytes_written = write_vbin(output_bin, dataset["dim"], vectors, masks)

    meta_payload = {
        "schema_version": dataset["schema_version"],
        "name": dataset["name"],
        "description": dataset["description"],
        "dim": dataset["dim"],
        "count": dataset["count"],
        "dimensions": dataset["dimensions"],
        "bitmask_flags": dataset["bitmask_flags"],
        "flag_groups": dataset["flag_groups"],
        "items": [
            {
                "index": item["index"],
                "id": item["id"],
                "name": item["name"],
                "category": item["category"],
                "region": item["region"],
                "notes": item["notes"],
                "tags": item["tags"],
                "bitmask": item["bitmask"],
                "bitmask_hex": item["bitmask_hex"],
            }
            for item in dataset["items"]
        ],
    }
    output_meta.parent.mkdir(parents=True, exist_ok=True)
    output_meta.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    if verify:
        verify_with_c_engine(output_bin, dataset, lib_path=lib_path)

    return {
        "count": dataset["count"],
        "dim": dataset["dim"],
        "bytes_written": bytes_written,
        "output_bin": output_bin,
        "output_meta": output_meta,
        "verified": verify,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile Cuisine & Flavor JSON dataset into VecCore .vbin format."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input JSON dataset path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-bin",
        type=Path,
        default=DEFAULT_OUTPUT_BIN,
        help=f"Output .vbin binary path (default: {DEFAULT_OUTPUT_BIN})",
    )
    parser.add_argument(
        "--output-meta",
        type=Path,
        default=DEFAULT_OUTPUT_META,
        help=f"Output sidecar metadata JSON path (default: {DEFAULT_OUTPUT_META})",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Reload the generated .vbin via the C VecCore FFI library and verify bit-exact parity.",
    )
    parser.add_argument(
        "--lib-path",
        type=Path,
        default=None,
        help="Optional explicit path to libveccore shared library (used with --verify).",
    )
    args = parser.parse_args(argv)

    summary = build_flavor_db(
        input_path=args.input,
        output_bin=args.output_bin,
        output_meta=args.output_meta,
        verify=args.verify,
        lib_path=args.lib_path,
    )
    verified_msg = " [C FFI verified]" if summary["verified"] else ""
    print(
        f"Built {summary['output_bin']} ({summary['bytes_written']} bytes: "
        f"{summary['count']} vectors x {summary['dim']}D) and "
        f"{summary['output_meta']}{verified_msg}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
