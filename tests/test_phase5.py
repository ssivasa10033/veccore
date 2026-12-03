"""Unit and integration tests for the flavor dataset pipeline (.vbin compiler) and CLI."""

from __future__ import annotations

import copy
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for directory in (PYTHON_DIR, SCRIPTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import build_flavor_db  # noqa: E402
from build_flavor_db import (  # noqa: E402
    DEFAULT_INPUT,
    DatasetValidationError,
    VBIN_HEADER_FMT,
    VBIN_HEADER_SIZE,
    VBIN_MAGIC,
    VBIN_VERSION,
    build_flavor_db as run_build_flavor_db,
    load_and_validate_dataset,
)
import cli as flavor_cli  # noqa: E402
from cli import CLIError, FlavorCatalog, FlavorCLI  # noqa: E402
from veccore import Metric, VecStore, load_library  # noqa: E402


def _has_shared_library() -> bool:
    try:
        load_library()
        return True
    except FileNotFoundError:
        return False


HAS_SHARED_LIB = _has_shared_library()


class TestBuildFlavorDB(unittest.TestCase):
    """Verify flavors.json schema, validation rules, and exact .vbin v1 binary compilation."""

    def test_seed_dataset_meets_spec_and_compiles_valid_vbin(self) -> None:
        raw = json.loads(DEFAULT_INPUT.read_text(encoding="utf-8"))
        dataset = load_and_validate_dataset(raw)

        self.assertEqual(dataset["dim"], 16)
        self.assertGreaterEqual(dataset["count"], 50)
        self.assertGreaterEqual(len(dataset["bitmask_flags"]), 35)

        ids = {item["id"] for item in dataset["items"]}
        self.assertIn("sri_lankan_tamil", ids)
        self.assertIn("brazilian", ids)
        self.assertIn("coconut_milk", ids)
        self.assertIn("cashew", ids)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_bin = Path(tmpdir) / "flavors.vbin"
            out_meta = Path(tmpdir) / "flavors.meta.json"
            summary = run_build_flavor_db(
                input_path=DEFAULT_INPUT,
                output_bin=out_bin,
                output_meta=out_meta,
                verify=False,
            )

            expected_bytes = (
                VBIN_HEADER_SIZE
                + dataset["count"] * dataset["dim"] * 4
                + dataset["count"] * 8
            )
            self.assertEqual(summary["bytes_written"], expected_bytes)
            self.assertEqual(out_bin.stat().st_size, expected_bytes)

            # Inspect raw binary header and payload directly
            blob = out_bin.read_bytes()
            magic, version, dim, count = struct.unpack_from(VBIN_HEADER_FMT, blob, 0)
            self.assertEqual(magic, VBIN_MAGIC)
            self.assertEqual(version, VBIN_VERSION)
            self.assertEqual(dim, 16)
            self.assertEqual(count, dataset["count"])

            float_end = VBIN_HEADER_SIZE + count * dim * 4
            unpacked_masks = struct.unpack_from(f"<{count}Q", blob, float_end)
            for item, mask in zip(dataset["items"], unpacked_masks):
                self.assertEqual(mask, item["bitmask"])

            # Verify sidecar metadata file matches binary dimensions and count
            meta = json.loads(out_meta.read_text(encoding="utf-8"))
            self.assertEqual(meta["dim"], dim)
            self.assertEqual(meta["count"], count)
            self.assertEqual(len(meta["items"]), count)

    def test_validation_rejects_corrupt_or_inconsistent_datasets(self) -> None:
        base = json.loads(DEFAULT_INPUT.read_text(encoding="utf-8"))

        # Duplicate item ID
        dup = copy.deepcopy(base)
        dup["items"].append(copy.deepcopy(dup["items"][0]))
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(dup)

        # Unknown bitmask tag
        bad_tag = copy.deepcopy(base)
        bad_tag["items"][0]["tags"].append("NONEXISTENT_COMPOUND")
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(bad_tag)

        # Vector dimension mismatch
        bad_dim = copy.deepcopy(base)
        bad_dim["items"][0]["vector"] = bad_dim["items"][0]["vector"][:-1]
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(bad_dim)

        # Non-finite float value
        bad_nan = copy.deepcopy(base)
        bad_nan["items"][0]["vector"][0] = float("nan")
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(bad_nan)

        # Bit position collision
        bad_collision = copy.deepcopy(base)
        bad_collision["bitmask_flags"]["SPICY"] = bad_collision["bitmask_flags"]["SOUR"]
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(bad_collision)

        # Bit position out of uint64 range
        bad_bit = copy.deepcopy(base)
        bad_bit["bitmask_flags"]["OVERFLOW_BIT"] = 64
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(bad_bit)

        # Invalid category
        bad_cat = copy.deepcopy(base)
        bad_cat["items"][0]["category"] = "beverage"
        with self.assertRaises(DatasetValidationError):
            load_and_validate_dataset(bad_cat)


class TestFlavorCatalogUnit(unittest.TestCase):
    """Verify metadata resolution, bitmask parsing, and non-FFI CLI helpers."""

    def setUp(self) -> None:
        raw = json.loads(DEFAULT_INPUT.read_text(encoding="utf-8"))
        dataset = load_and_validate_dataset(raw)
        self.catalog = FlavorCatalog(dataset)

    def test_resolve_item_by_slug_name_and_fuzzy_error(self) -> None:
        by_slug = self.catalog.resolve_item("sri_lankan_tamil")
        by_name = self.catalog.resolve_item("Sri Lankan Tamil")
        self.assertEqual(by_slug["index"], by_name["index"])

        with self.assertRaises(CLIError) as ctx:
            self.catalog.resolve_item("sri_lankan_taml")
        self.assertIn("sri_lankan_tamil", str(ctx.exception))

    def test_parse_tags_including_high_bits_and_errors(self) -> None:
        mask, tags = self.catalog.parse_tags(["spicy,vegan", "CONTAINS_NUTS"])
        expected = (
            (1 << self.catalog.bitmask_flags["SPICY"])
            | (1 << self.catalog.bitmask_flags["VEGAN"])
            | (1 << self.catalog.bitmask_flags["CONTAINS_NUTS"])
        )
        self.assertEqual(mask, expected)
        self.assertEqual(tags, ["SPICY", "VEGAN", "CONTAINS_NUTS"])
        # Bit 32/34 are above 32-bit int width
        self.assertGreater(mask, 1 << 32)

        with self.assertRaises(CLIError) as ctx:
            self.catalog.parse_tags(["SPICYY"])
        self.assertIn("SPICY", str(ctx.exception))

    def test_list_tags_and_filter_commands(self) -> None:
        buf = io.StringIO()
        cli = FlavorCLI(store=None, catalog=self.catalog, out=buf)

        cli.execute_tokens(["list", "--category", "cuisine"])
        out_list = buf.getvalue()
        self.assertIn("sri_lankan_tamil", out_list)
        self.assertIn("brazilian", out_list)
        self.assertNotIn("Ingredients", out_list)

        buf.seek(0)
        buf.truncate(0)
        cli.execute_tokens(["tags"])
        out_tags = buf.getvalue()
        self.assertIn("LINALOOL", out_tags)
        self.assertIn("CONTAINS_NUTS", out_tags)

        buf.seek(0)
        buf.truncate(0)
        cli.execute_tokens(["filter", "--require", "INGREDIENT,CONTAINS_NUTS"])
        out_filter = buf.getvalue()
        self.assertIn("cashew", out_filter)
        self.assertIn("peanut", out_filter)


@unittest.skipUnless(HAS_SHARED_LIB, "VecCore shared library is not built in this environment")
class TestPhase5CLIIntegration(unittest.TestCase):
    """End-to-end tests compiling flavors.vbin and querying through C libveccore + CLI."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.vbin_path = Path(self._tmpdir.name) / "flavors.vbin"
        self.meta_path = Path(self._tmpdir.name) / "flavors.meta.json"
        run_build_flavor_db(
            input_path=DEFAULT_INPUT,
            output_bin=self.vbin_path,
            output_meta=self.meta_path,
            verify=True,
        )
        self.catalog = FlavorCatalog.load(self.meta_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_blend_sri_lankan_tamil_brazilian_and_dietary_exclusion(self) -> None:
        with VecStore.load(self.vbin_path) as store:
            buf = io.StringIO()
            cli = FlavorCLI(store, self.catalog, out=buf)

            cli.execute_tokens(["blend", "sri_lankan_tamil", "brazilian", "--top-k", "5"])
            out = buf.getvalue()
            self.assertIn("Fusion Blend: 50% Sri Lankan Tamil + 50% Brazilian", out)
            self.assertIn("ingredient", out)
            self.assertNotIn("cuisine", out.splitlines()[-1])

            # Verify excluded_mask removes nut ingredients cleanly at the C level
            id_sl = self.catalog.resolve_item("sri_lankan_tamil")["index"]
            id_br = self.catalog.resolve_item("brazilian")["index"]
            mid = store.blend(id_sl, id_br, weight_a=0.5)
            ing_mask = 1 << self.catalog.bitmask_flags["INGREDIENT"]
            nut_mask = 1 << self.catalog.bitmask_flags["CONTAINS_NUTS"]

            hits = store.search(
                mid,
                top_k=15,
                metric=Metric.COSINE,
                required_mask=ing_mask,
                excluded_mask=nut_mask,
            )
            self.assertGreater(len(hits), 0)
            for hit in hits:
                meta = self.catalog.by_index[hit.id]
                self.assertEqual(meta["category"], "ingredient")
                self.assertNotIn("CONTAINS_NUTS", meta["tags"])

    def test_search_metrics_and_bitmask_filters_via_cli(self) -> None:
        with VecStore.load(self.vbin_path) as store:
            buf = io.StringIO()
            cli = FlavorCLI(store, self.catalog, out=buf)

            cli.execute_tokens(
                [
                    "search",
                    "curry_leaf",
                    "--require",
                    "VEGAN,AROMATIC",
                    "--exclude",
                    "ALLIUM",
                    "--only",
                    "ingredients",
                    "--top-k",
                    "5",
                ]
            )
            out = buf.getvalue()
            self.assertIn("Search: Curry Leaf", out)
            # Curry leaf itself is omitted by default
            data_rows = out.splitlines()[3:]
            self.assertEqual(len(data_rows), 5)
            for row in data_rows:
                self.assertNotIn("  curry_leaf  ", row)
                self.assertNotIn("  garlic  ", row)

            # Euclidean and Dot metrics
            buf.seek(0)
            buf.truncate(0)
            cli.execute_tokens(["search", "turmeric", "--metric", "euclidean", "--top-k", "3"])
            self.assertIn("L2 Dist", buf.getvalue())

            buf.seek(0)
            buf.truncate(0)
            cli.execute_tokens(["search", "turmeric", "--metric", "dot", "--top-k", "3"])
            self.assertIn("Dot Score", buf.getvalue())

    def test_info_and_oneshot_main_entrypoint(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = flavor_cli.main(
            [
                "--db",
                str(self.vbin_path),
                "--meta",
                str(self.meta_path),
                "info",
                "sri_lankan_tamil",
            ],
            out=stdout,
            err=stderr,
        )
        self.assertEqual(rc, 0, stderr.getvalue())
        output = stdout.getvalue()
        self.assertIn("Sri Lankan Tamil (sri_lankan_tamil)", output)
        self.assertIn("16-D Flavor Profile:", output)
        self.assertIn("pungent_heat", output)

        # Invalid weight returns non-zero exit code cleanly
        stdout_err = io.StringIO()
        stderr_err = io.StringIO()
        rc_bad = flavor_cli.main(
            [
                "--db",
                str(self.vbin_path),
                "--meta",
                str(self.meta_path),
                "blend",
                "sri_lankan_tamil",
                "brazilian",
                "--weight",
                "1.5",
            ],
            out=stdout_err,
            err=stderr_err,
        )
        self.assertEqual(rc_bad, 2)
        self.assertIn("weight_a", stderr_err.getvalue())

        # Contradictory masks return non-zero exit code cleanly
        stderr_conflict = io.StringIO()
        rc_conflict = flavor_cli.main(
            [
                "--db",
                str(self.vbin_path),
                "--meta",
                str(self.meta_path),
                "blend",
                "sri_lankan_tamil",
                "brazilian",
                "--require",
                "SPICY",
                "--exclude",
                "SPICY",
            ],
            out=io.StringIO(),
            err=stderr_conflict,
        )
        self.assertEqual(rc_conflict, 2)
        self.assertIn("Contradictory", stderr_conflict.getvalue())


if __name__ == "__main__":
    unittest.main()
