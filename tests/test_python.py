"""Unit and integration tests for the VecCore Python ctypes FFI wrapper."""

from __future__ import annotations

import ctypes
import gc
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import veccore  # noqa: E402
from veccore import Metric, SearchResult, VecStore, VectorEngine, load_library  # noqa: E402

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


class TestCtypesABI(unittest.TestCase):
    """Verify explicit ctypes argtypes/restype declarations to prevent 64-bit truncation."""

    def test_all_exported_functions_have_explicit_signatures(self) -> None:
        lib = load_library()
        expected_restypes = {
            "vec_create": ctypes.c_void_p,
            "vec_destroy": None,
            "vec_count": ctypes.c_size_t,
            "vec_capacity": ctypes.c_size_t,
            "vec_dim": ctypes.c_size_t,
            "vec_get_vector": ctypes.POINTER(ctypes.c_float),
            "vec_get_mask": ctypes.c_int,
            "vec_add": ctypes.c_int,
            "vec_add_batch": ctypes.c_int,
            "vec_update": ctypes.c_int,
            "vec_save": ctypes.c_int,
            "vec_load": ctypes.c_void_p,
            "vec_dot_product": ctypes.c_float,
            "vec_cosine_similarity": ctypes.c_float,
            "vec_euclidean_distance": ctypes.c_float,
            "vec_search": ctypes.c_size_t,
            "vec_search_range": ctypes.c_size_t,
            "vec_blend": ctypes.c_int,
        }
        for fn_name, expected_restype in expected_restypes.items():
            fn = getattr(lib, fn_name)
            self.assertIsNotNone(fn.argtypes, f"{fn_name}.argtypes must be set")
            self.assertEqual(
                fn.restype,
                expected_restype,
                f"{fn_name}.restype mismatch",
            )


class TestVecStoreLifecycle(unittest.TestCase):
    """Verify creation, properties, context manager, idempotent close, and GC cleanup."""

    def test_properties_and_readonly(self) -> None:
        with VecStore(dim=4, capacity=2) as store:
            self.assertFalse(store.closed)
            self.assertEqual(store.dim, 4)
            self.assertEqual(store.count, 0)
            self.assertEqual(len(store), 0)
            self.assertEqual(store.capacity, 2)
            self.assertIn("dim=4", repr(store))

            with self.assertRaises(AttributeError):
                store.count = 10  # type: ignore[misc]
            with self.assertRaises(AttributeError):
                store.capacity = 10  # type: ignore[misc]
            with self.assertRaises(AttributeError):
                store.dim = 10  # type: ignore[misc]

        self.assertTrue(store.closed)
        self.assertEqual(repr(store), "VecStore(closed)")

    def test_default_capacity(self) -> None:
        with VecStore(dim=3) as store:
            self.assertGreaterEqual(store.capacity, 1)
            self.assertEqual(store.count, 0)
            self.assertEqual(store.dim, 3)

    def test_idempotent_close_and_context_manager_on_exception(self) -> None:
        store = VecStore(dim=3, capacity=4)
        try:
            with store:
                store.add([1.0, 0.0, 0.0])
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        self.assertTrue(store.closed)
        # Calling close() repeatedly must be a safe no-op (no double-free).
        store.close()
        store.close()

    def test_gc_destructor_cleanup(self) -> None:
        store = VecStore(dim=8, capacity=4)
        store.add([float(i) for i in range(8)], bitmask=0xAB)
        del store
        gc.collect()


class TestAddAndSearch(unittest.TestCase):
    """Verify add, dynamic growth, all 3 metrics, and 64-bit bitmask filtering."""

    def test_add_growth_and_retrieval(self) -> None:
        with VecStore(dim=3, capacity=2) as store:
            high_mask = (1 << 63) | (1 << 32) | 0x5
            for i in range(40):
                vec_id = store.add([float(i), float(i) + 0.5, -float(i)], bitmask=high_mask ^ i)
                self.assertEqual(vec_id, i)

            self.assertEqual(store.count, 40)
            self.assertGreaterEqual(store.capacity, 40)
            self.assertEqual(store.get_vector(0), [0.0, 0.5, 0.0])
            self.assertEqual(store.get_vector(39), [39.0, 39.5, -39.0])
            self.assertEqual(store.get_mask(0), high_mask)
            self.assertEqual(store.get_mask(39), high_mask ^ 39)

    def test_search_cosine_euclidean_and_dot(self) -> None:
        with VecStore(dim=2, capacity=4) as store:
            store.add([1.0, 0.0])   # id 0
            store.add([0.0, 1.0])   # id 1
            store.add([2.0, 0.0])   # id 2 (same direction as 0, larger norm)
            store.add([-1.0, 0.0])  # id 3 (opposite)

            # Cosine: ids 0 and 2 tie at 1.0 -> deterministic ascending ID tie-break
            cos = store.search([1.0, 0.0], top_k=4, metric=Metric.COSINE)
            self.assertEqual([r.id for r in cos], [0, 2, 1, 3])
            self.assertAlmostEqual(cos[0].score, 1.0, places=5)
            self.assertAlmostEqual(cos[1].score, 1.0, places=5)
            self.assertAlmostEqual(cos[2].score, 0.0, places=5)
            self.assertAlmostEqual(cos[3].score, -1.0, places=5)
            self.assertIsInstance(cos[0], SearchResult)

            # Euclidean: ascending distance; id 0 is distance 0.0, id 2 is distance 1.0
            euc = store.search([1.0, 0.0], top_k=3, metric=Metric.EUCLIDEAN)
            self.assertEqual([r.id for r in euc], [0, 2, 1])
            self.assertAlmostEqual(euc[0].score, 0.0, places=5)
            self.assertAlmostEqual(euc[1].score, 1.0, places=5)
            self.assertAlmostEqual(euc[2].score, math.sqrt(2.0), places=5)

            # Dot product: descending; id 2 scores 2.0, id 0 scores 1.0
            dot = store.search([1.0, 0.0], top_k=2, metric=Metric.DOT)
            self.assertEqual([r.id for r in dot], [2, 0])
            self.assertAlmostEqual(dot[0].score, 2.0, places=5)
            self.assertAlmostEqual(dot[1].score, 1.0, places=5)

    def test_search_edge_cases(self) -> None:
        with VecStore(dim=3) as store:
            # Empty store returns []
            self.assertEqual(store.search([1.0, 0.0, 0.0], top_k=5), [])

            store.add([0.0, 0.0, 0.0])  # zero-norm vector
            store.add([1.0, 0.0, 0.0])

            # top_k == 0 returns []
            self.assertEqual(store.search([1.0, 0.0, 0.0], top_k=0), [])

            # top_k larger than count returns all matching vectors
            res = store.search([1.0, 0.0, 0.0], top_k=100, metric=Metric.COSINE)
            self.assertEqual([r.id for r in res], [1, 0])
            self.assertAlmostEqual(res[0].score, 1.0, places=5)
            self.assertAlmostEqual(res[1].score, 0.0, places=5)

    def test_bitmask_filtering_including_high_64bit_flags(self) -> None:
        SPICY = 1 << 0
        CITRUS = 1 << 1
        ALLERGEN_NUT = 1 << 2
        HIGH_COMPOUND = 1 << 63  # Validates full 64-bit uint64_t across FFI

        with VecStore(dim=2) as store:
            store.add([1.0, 0.0], bitmask=SPICY | CITRUS | HIGH_COMPOUND)      # id 0
            store.add([0.99, 0.1], bitmask=SPICY | ALLERGEN_NUT | HIGH_COMPOUND)  # id 1
            store.add([0.95, 0.2], bitmask=SPICY | CITRUS)                     # id 2
            store.add([0.90, 0.3], bitmask=CITRUS | HIGH_COMPOUND)             # id 3

            # Require SPICY + HIGH_COMPOUND, exclude ALLERGEN_NUT -> only id 0
            hits = store.search(
                [1.0, 0.0],
                top_k=10,
                metric=Metric.COSINE,
                required_mask=SPICY | HIGH_COMPOUND,
                excluded_mask=ALLERGEN_NUT,
            )
            self.assertEqual([h.id for h in hits], [0])

            # Require HIGH_COMPOUND, exclude ALLERGEN_NUT -> ids 0 and 3
            hits = store.search(
                [1.0, 0.0],
                top_k=10,
                metric=Metric.COSINE,
                required_mask=HIGH_COMPOUND,
                excluded_mask=ALLERGEN_NUT,
            )
            self.assertEqual([h.id for h in hits], [0, 3])

            # Contradictory masks -> []
            hits = store.search(
                [1.0, 0.0],
                top_k=10,
                required_mask=SPICY,
                excluded_mask=SPICY,
            )
            self.assertEqual(hits, [])


class TestBlend(unittest.TestCase):
    """Verify C vec_blend FFI wrapper, validation, and VectorEngine alias."""

    def test_vector_engine_alias(self) -> None:
        self.assertIs(VectorEngine, VecStore)

    def test_blend_midpoint_endpoints_and_search(self) -> None:
        CUISINE = 1 << 0
        INGREDIENT = 1 << 1

        with VecStore(dim=4) as store:
            id_a = store.add([1.0, 0.0, 0.8, 0.2], bitmask=CUISINE)
            id_b = store.add([0.0, 1.0, 0.2, 0.8], bitmask=CUISINE)
            id_bridge = store.add([0.5, 0.5, 0.5, 0.5], bitmask=INGREDIENT)
            store.add([0.0, 0.0, 0.0, 1.0], bitmask=INGREDIENT)

            # Default 50/50 midpoint
            mid = store.blend(id_a, id_b)
            for got, exp in zip(mid, [0.5, 0.5, 0.5, 0.5]):
                self.assertAlmostEqual(got, exp, places=5)

            # Endpoints: 1.0 -> vec[id_a], 0.0 -> vec[id_b]
            for got, exp in zip(store.blend(id_a, id_b, weight_a=1.0), [1.0, 0.0, 0.8, 0.2]):
                self.assertAlmostEqual(got, exp, places=5)
            for got, exp in zip(store.blend(id_a, id_b, weight_a=0.0), [0.0, 1.0, 0.2, 0.8]):
                self.assertAlmostEqual(got, exp, places=5)

            # Asymmetric weight
            asym = store.blend(id_a, id_b, weight_a=0.25)
            for got, exp in zip(asym, [0.25, 0.75, 0.35, 0.65]):
                self.assertAlmostEqual(got, exp, places=5)

            # Self-blend
            for got, exp in zip(store.blend(id_a, id_a, weight_a=0.33), [1.0, 0.0, 0.8, 0.2]):
                self.assertAlmostEqual(got, exp, places=5)

            # End-to-end blend -> filtered search surfaces bridge ingredient at rank #1
            hits = store.search(mid, top_k=2, metric=Metric.COSINE, required_mask=INGREDIENT)
            self.assertEqual(hits[0].id, id_bridge)
            self.assertAlmostEqual(hits[0].score, 1.0, places=5)

    def test_blend_validation_and_edge_cases(self) -> None:
        with VecStore(dim=3) as store:
            store.add([1.0, 0.0, 0.0])
            store.add([0.0, 1.0, 0.0])

            # Out-of-bounds IDs
            with self.assertRaises(IndexError):
                store.blend(-1, 0)
            with self.assertRaises(IndexError):
                store.blend(0, 2)
            with self.assertRaises(IndexError):
                store.blend(99, 0)

            # Invalid ID types
            with self.assertRaises(TypeError):
                store.blend(True, 0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                store.blend(0, "1")  # type: ignore[arg-type]

            # Out-of-range and non-finite weights
            for bad_weight in (-0.001, 1.001, -1.0, 2.0, float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    store.blend(0, 1, weight_a=bad_weight)

            # Invalid weight types
            with self.assertRaises(TypeError):
                store.blend(0, 1, weight_a=True)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                store.blend(0, 1, weight_a="0.5")  # type: ignore[arg-type]

        # Use after close
        with self.assertRaises(ValueError):
            store.blend(0, 1)


class TestBinaryIO(unittest.TestCase):
    """Verify .vbin save/load round-trips."""

    def test_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "flavors.vbin"
            mask0 = 0x0000_0000_0000_0005
            mask1 = 0xFFFF_FFFF_FFFF_FFFF
            mask2 = 1 << 62

            with VecStore(dim=3, capacity=2) as store:
                store.add([0.25, 0.5, 0.75], bitmask=mask0)
                store.add([1.0, -2.0, 3.0], bitmask=mask1)
                store.add([0.0, 1.0, 0.0], bitmask=mask2)
                expected_hits = store.search([0.25, 0.5, 0.75], top_k=3, metric=Metric.COSINE)
                store.save(bin_path)

            with VecStore.load(bin_path) as loaded:
                self.assertEqual(loaded.dim, 3)
                self.assertEqual(loaded.count, 3)
                self.assertEqual(loaded.get_vector(0), [0.25, 0.5, 0.75])
                self.assertEqual(loaded.get_vector(1), [1.0, -2.0, 3.0])
                self.assertEqual(loaded.get_vector(2), [0.0, 1.0, 0.0])
                self.assertEqual(loaded.get_mask(0), mask0)
                self.assertEqual(loaded.get_mask(1), mask1)
                self.assertEqual(loaded.get_mask(2), mask2)

                loaded_hits = loaded.search([0.25, 0.5, 0.75], top_k=3, metric=Metric.COSINE)
                self.assertEqual(loaded_hits, expected_hits)

                # Loaded store remains mutable and supports subsequent adds
                new_id = loaded.add([4.0, 5.0, 6.0], bitmask=0x10)
                self.assertEqual(new_id, 3)
                self.assertEqual(loaded.count, 4)

    def test_save_load_empty_store_with_str_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = str(Path(tmpdir) / "empty.vbin")
            with VecStore(dim=5) as store:
                store.save(bin_path)

            with VecStore.load(bin_path) as loaded:
                self.assertEqual(loaded.dim, 5)
                self.assertEqual(loaded.count, 0)
                self.assertGreaterEqual(loaded.capacity, 1)


@unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
class TestNumPyInterop(unittest.TestCase):
    """Verify zero-copy float32 fast path, non-contiguous views, and dtype conversion."""

    def test_zero_copy_fast_path_for_contiguous_float32(self) -> None:
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        owner, ptr = veccore._prepare_float32_buffer(arr, expected_dim=4)
        # Zero-copy: owner must be the exact same ndarray object with identical data pointer
        self.assertIs(owner, arr)
        self.assertEqual(ctypes.cast(ptr, ctypes.c_void_p).value, arr.ctypes.data)

    def test_numpy_dtypes_and_non_contiguous_views(self) -> None:
        with VecStore(dim=4) as store:
            # C-contiguous float32 (zero-copy)
            v_f32 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            # float64 (converted cleanly)
            v_f64 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            # Strided non-contiguous float32 slice
            base = np.array([0.0, 99.0, 0.0, 99.0, 1.0, 99.0, 0.0, 99.0], dtype=np.float32)
            v_strided = base[::2]
            self.assertFalse(v_strided.flags.c_contiguous)
            # Column slice of a 2-D matrix (non-contiguous)
            mat = np.array(
                [
                    [9.0, 0.0],
                    [9.0, 0.0],
                    [9.0, 0.0],
                    [9.0, 1.0],
                ],
                dtype=np.float32,
            )
            v_col = mat[:, 1]
            self.assertFalse(v_col.flags.c_contiguous)

            store.add(v_f32, bitmask=1)
            store.add(v_f64, bitmask=2)
            store.add(v_strided, bitmask=4)
            store.add(v_col, bitmask=8)

            self.assertEqual(store.get_vector(0), [1.0, 0.0, 0.0, 0.0])
            self.assertEqual(store.get_vector(1), [0.0, 1.0, 0.0, 0.0])
            self.assertEqual(store.get_vector(2), [0.0, 0.0, 1.0, 0.0])
            self.assertEqual(store.get_vector(3), [0.0, 0.0, 0.0, 1.0])

            # Search with non-contiguous float64 query matches Python list query identically
            q_slice = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)[::2]
            hits_np = store.search(q_slice, top_k=4, metric=Metric.COSINE)
            hits_list = store.search([0.0, 0.0, 1.0, 0.0], top_k=4, metric=Metric.COSINE)
            self.assertEqual(hits_np, hits_list)
            self.assertEqual(hits_np[0].id, 2)
            self.assertAlmostEqual(hits_np[0].score, 1.0, places=5)

    def test_numpy_invalid_shapes(self) -> None:
        with VecStore(dim=4) as store:
            with self.assertRaises(ValueError):
                store.add(np.zeros((2, 2), dtype=np.float32))
            with self.assertRaises(ValueError):
                store.add(np.array(1.0, dtype=np.float32))
            with self.assertRaises(ValueError):
                store.add(np.zeros(3, dtype=np.float32))
            with self.assertRaises(ValueError):
                store.search(np.zeros((1, 4), dtype=np.float32))


class TestErrorHandling(unittest.TestCase):
    """Verify invalid dimensions, missing/corrupt files, bad inputs, and use-after-close."""

    def test_invalid_constructor_args(self) -> None:
        with self.assertRaises(ValueError):
            VecStore(dim=0)
        with self.assertRaises(ValueError):
            VecStore(dim=-4)
        with self.assertRaises(TypeError):
            VecStore(dim=True)
        with self.assertRaises(ValueError):
            VecStore(dim=4, capacity=-1)

    def test_invalid_dimensions_and_types(self) -> None:
        with VecStore(dim=3) as store:
            # Wrong dimension on empty store must still raise ValueError
            with self.assertRaises(ValueError):
                store.search([1.0, 2.0])

            with self.assertRaises(ValueError):
                store.add([1.0, 2.0])
            with self.assertRaises(ValueError):
                store.add([1.0, 2.0, 3.0, 4.0])
            with self.assertRaises(TypeError):
                store.add("abc")
            with self.assertRaises(TypeError):
                store.add(b"abc")

            store.add([1.0, 2.0, 3.0])
            with self.assertRaises(ValueError):
                store.search([1.0, 2.0, 3.0], top_k=-1)
            with self.assertRaises(ValueError):
                store.search([1.0, 2.0, 3.0], metric=99)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                store.search([1.0, 2.0, 3.0], metric="cosine")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                store.add([1.0, 2.0, 3.0], bitmask=-1)
            with self.assertRaises(ValueError):
                store.add([1.0, 2.0, 3.0], bitmask=1 << 64)
            with self.assertRaises(IndexError):
                store.get_vector(1)
            with self.assertRaises(IndexError):
                store.get_mask(-1)

    def test_missing_and_corrupted_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.vbin"
            with self.assertRaises(FileNotFoundError):
                VecStore.load(missing)

            with self.assertRaises(IsADirectoryError):
                VecStore.load(tmpdir)

            # Corrupt magic
            bad_magic = Path(tmpdir) / "bad_magic.vbin"
            bad_magic.write_bytes(b"NOPE" + b"\x00" * 20)
            with self.assertRaises(ValueError):
                VecStore.load(bad_magic)

            # Truncated valid file
            valid_path = Path(tmpdir) / "valid.vbin"
            with VecStore(dim=3) as store:
                store.add([1.0, 2.0, 3.0], bitmask=7)
                store.save(valid_path)

            raw = valid_path.read_bytes()
            truncated = Path(tmpdir) / "truncated.vbin"
            truncated.write_bytes(raw[:-2])
            with self.assertRaises(ValueError):
                VecStore.load(truncated)

            # Trailing garbage byte
            trailing = Path(tmpdir) / "trailing.vbin"
            trailing.write_bytes(raw + b"\xFF")
            with self.assertRaises(ValueError):
                VecStore.load(trailing)

            # Save to nonexistent parent directory fails cleanly
            with VecStore(dim=3) as store:
                with self.assertRaises(OSError):
                    store.save(Path(tmpdir) / "no_such_dir" / "out.vbin")

    def test_use_after_close(self) -> None:
        store = VecStore(dim=3)
        store.add([1.0, 0.0, 0.0], bitmask=1)
        store.close()

        self.assertTrue(store.closed)
        with self.assertRaises(ValueError):
            _ = store.count
        with self.assertRaises(ValueError):
            _ = store.capacity
        with self.assertRaises(ValueError):
            _ = store.dim
        with self.assertRaises(ValueError):
            _ = len(store)
        with self.assertRaises(ValueError):
            store.add([1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            store.search([1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            store.get_vector(0)
        with self.assertRaises(ValueError):
            store.get_mask(0)
        with self.assertRaises(ValueError):
            store.save("/tmp/should_not_write.vbin")
        with self.assertRaises(ValueError):
            with store:
                pass


if __name__ == "__main__":
    unittest.main()
