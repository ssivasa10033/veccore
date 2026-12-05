"""Unit and C-FFI integration tests for the Streamlit-free dashboard engine module."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = REPO_ROOT / "dashboard"
PYTHON_DIR = REPO_ROOT / "python"
for _dir in (DASHBOARD_DIR, PYTHON_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from veccore import load_library  # noqa: E402


def _has_shared_lib() -> bool:
    try:
        load_library()
        return True
    except FileNotFoundError:
        return False


HAS_SHARED_LIB = _has_shared_lib()


@unittest.skipUnless(HAS_NUMPY, "NumPy is required for dashboard PCA and engine helpers")
class TestDashboardEngineUnit(unittest.TestCase):
    """Verify bitmask HUD formatting and pure-NumPy centered SVD PCA math."""

    def test_bitmask_hex_and_grouped_binary_formatting(self) -> None:
        from engine import format_bitmask_bin, format_bitmask_hex

        self.assertEqual(format_bitmask_hex(0), "0x0000000000000000")
        self.assertEqual(format_bitmask_hex(1 << 34), "0x0000000400000000")

        b = format_bitmask_bin(0xFF)
        groups = b.split(" ")
        self.assertEqual(len(groups), 8)
        self.assertTrue(all(len(g) == 8 for g in groups))
        self.assertEqual(groups[-1], "11111111")
        self.assertEqual(groups[0], "00000000")

    def test_pure_numpy_pca_2d_projection_and_linearity(self) -> None:
        from engine import compute_pca_2d

        rng = np.random.default_rng(7)
        mat = rng.standard_normal((25, 16)).astype(np.float32)
        pca = compute_pca_2d(mat)

        self.assertEqual(pca.coords.shape, (25, 2))
        self.assertEqual(pca.components.shape, (2, 16))
        ev1, ev2 = pca.explained_variance_pct
        self.assertGreater(ev1, 0.0)
        self.assertGreaterEqual(ev1, ev2)
        self.assertLessEqual(ev1 + ev2, 100.01)

        # Midpoint vector must project to the exact midpoint of the two projected endpoints
        x0, y0 = pca.project(mat[0])
        x1, y1 = pca.project(mat[1])
        xm, ym = pca.project(0.5 * mat[0] + 0.5 * mat[1])
        self.assertAlmostEqual(xm, 0.5 * (x0 + x1), places=5)
        self.assertAlmostEqual(ym, 0.5 * (y0 + y1), places=5)


@unittest.skipUnless(
    HAS_NUMPY and HAS_SHARED_LIB,
    "Requires NumPy and compiled VecCore shared library",
)
class TestDashboardEngineIntegration(unittest.TestCase):
    """Verify live C11 VecStore blend/search, bitmask gatekeeper, and telemetry."""

    def setUp(self) -> None:
        from engine import load_dashboard_context

        self._tmpdir = tempfile.TemporaryDirectory()
        self.vbin_path = Path(self._tmpdir.name) / "flavors.vbin"
        self.meta_path = Path(self._tmpdir.name) / "flavors.meta.json"
        self.ctx = load_dashboard_context(vbin_path=self.vbin_path, meta_path=self.meta_path)

    def tearDown(self) -> None:
        self.ctx.store.close()
        self._tmpdir.cleanup()

    def test_blend_query_and_dietary_exclusion_via_c11(self) -> None:
        from engine import run_dashboard_query

        outcome = run_dashboard_query(
            self.ctx,
            mode="blend",
            item_a_slug="sri_lankan_tamil",
            item_b_slug="brazilian",
            weight_a=0.5,
            metric_label="Cosine Similarity",
            top_k=5,
            category_scope="Ingredients only",
            require_tags=["AROMATIC"],
            exclude_tags=["CONTAINS_NUTS"],
        )

        self.assertEqual(outcome.total_count, 62)
        self.assertGreater(outcome.passed_count, 0)
        self.assertLess(outcome.passed_count, outcome.total_count)
        self.assertGreaterEqual(outcome.latency_us, 0.0)
        self.assertEqual(len(outcome.hits), 5)

        for hit in outcome.hits:
            self.assertEqual(hit.category, "ingredient")
            self.assertIn("AROMATIC", hit.tags)
            self.assertNotIn("CONTAINS_NUTS", hit.tags)

    def test_single_item_l2_search_contradictory_mask_and_telemetry(self) -> None:
        from engine import get_engine_telemetry, run_dashboard_query

        outcome = run_dashboard_query(
            self.ctx,
            mode="search",
            item_a_slug="curry_leaf",
            metric_label="Euclidean Distance (L2)",
            top_k=4,
            category_scope="Ingredients only",
            require_tags=["VEGAN"],
            exclude_tags=["ALLIUM"],
        )
        self.assertEqual(len(outcome.hits), 4)
        # L2 distances must be sorted ascending
        scores = [h.score for h in outcome.hits]
        self.assertEqual(scores, sorted(scores))
        for hit in outcome.hits:
            self.assertNotEqual(hit.slug, "curry_leaf")
            self.assertNotIn("ALLIUM", hit.tags)

        # Contradictory mask raises clean ValueError
        with self.assertRaises(ValueError):
            run_dashboard_query(
                self.ctx,
                mode="search",
                item_a_slug="curry_leaf",
                require_tags=["SPICY"],
                exclude_tags=["SPICY"],
            )

        telem = get_engine_telemetry(self.ctx)
        self.assertEqual(telem["count"], 62)
        self.assertEqual(telem["dim"], 16)
        self.assertEqual(telem["norms_array_bytes"], telem["capacity"] * 4)
        self.assertEqual(telem["vbin_file_bytes"], 4488)
        self.assertGreaterEqual(telem["allocated_ram_bytes"], telem["active_payload_bytes"])


if __name__ == "__main__":
    unittest.main()
