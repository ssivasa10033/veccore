"""Regression tests for the review fixes (docs/fixes/)."""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from veccore import Metric, SearchResult, VecStore  # noqa: E402

import numpy as np  # noqa: E402  (dev dependency, installed in CI)


def _vbin_bytes(dim: int, rows: list[list[float]], masks: list[int]) -> bytes:
    header = b"VCOR" + struct.pack("<IQQ", 1, dim, len(rows))
    floats = struct.pack(f"<{len(rows) * dim}f", *[x for r in rows for x in r])
    return header + floats + struct.pack(f"<{len(masks)}Q", *masks)


class TestNonFiniteInputs(unittest.TestCase):
    """Fix 01: NaN/Inf can no longer enter the store or a query."""

    def test_add_rejects_nan_and_inf(self) -> None:
        with VecStore(dim=3) as store:
            for bad in (
                [1.0, float("nan"), 0.0],
                [float("inf"), 0.0, 0.0],
                np.array([0.0, 0.0, -np.inf], dtype=np.float32),
                [1e39, 0.0, 0.0],  # finite double, overflows to inf as float32
            ):
                with self.assertRaises(ValueError):
                    store.add(bad)
            self.assertEqual(store.count, 0)
            store.add([1.0, 2.0, 3.0])
            self.assertEqual(store.count, 1)

    def test_search_rejects_non_finite_query(self) -> None:
        with VecStore(dim=2) as store:
            store.add([1.0, 0.0])
            for metric in Metric:
                with self.assertRaises(ValueError):
                    store.search([float("nan"), 1.0], metric=metric)

    def test_update_and_batch_reject_non_finite(self) -> None:
        with VecStore(dim=2) as store:
            store.add([1.0, 0.0], bitmask=3)
            with self.assertRaises(ValueError):
                store.update(0, [float("nan"), 0.0])
            self.assertEqual(store.get_vector(0), [1.0, 0.0])
            self.assertEqual(store.get_mask(0), 3)
            with self.assertRaises(ValueError):
                store.add_batch(np.array([[1.0, 2.0], [np.nan, 0.0]], dtype=np.float32))
            with self.assertRaises(ValueError):
                store.add_batch([[1.0, 2.0], [0.0, float("inf")]])
            self.assertEqual(store.count, 1)

    def test_nan_never_ranks_first(self) -> None:
        # Finite but huge values overflow to NaN inside cosine/dot; they must rank last.
        with VecStore(dim=2) as store:
            store.add([1.0, 0.0])
            store.add([3e38, 3e38])
            store.add([0.9, 0.1])
            store.add([0.0, 1.0])
            cos = store.search([1.0, 1.0], top_k=4, metric=Metric.COSINE)
            self.assertEqual(cos[-1].id, 1)
            self.assertTrue(math.isnan(cos[-1].score))
            self.assertFalse(any(math.isnan(r.score) for r in cos[:-1]))
            top1 = store.search([3e38, -3e38], top_k=1, metric=Metric.DOT)
            self.assertNotEqual(top1[0].id, 1)

    def test_load_rejects_nan_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nan.vbin"
            path.write_bytes(_vbin_bytes(2, [[1.0, float("nan")]], [0]))
            with self.assertRaises(ValueError):
                VecStore.load(path)


class TestBatchUpdateParallel(unittest.TestCase):
    """Fix 09: add_batch, update, and multi-threaded search."""

    def test_add_batch_numpy_and_lists(self) -> None:
        rng = np.random.default_rng(1)
        mat = rng.standard_normal((500, 8)).astype(np.float32)
        masks = np.arange(500, dtype=np.uint64)
        with VecStore(dim=8) as store:
            ids = store.add_batch(mat, masks)
            self.assertEqual(ids, range(0, 500))
            self.assertEqual(store.count, 500)
            self.assertEqual(store.get_mask(499), 499)
            np.testing.assert_array_equal(np.array(store.get_vector(123), dtype=np.float32), mat[123])

            ids2 = store.add_batch([[1.0] * 8, [2.0] * 8], [7, 9])
            self.assertEqual(ids2, range(500, 502))
            self.assertEqual(store.get_mask(501), 9)

            ids3 = store.add_batch(mat[:3])  # no masks -> zero
            self.assertEqual(ids3, range(502, 505))
            self.assertEqual(store.get_mask(504), 0)

            self.assertEqual(store.add_batch(np.zeros((0, 8), dtype=np.float32)), range(505, 505))

            with self.assertRaises(ValueError):
                store.add_batch(mat[:, :4])
            with self.assertRaises(ValueError):
                store.add_batch(mat[:2], [1])
            with self.assertRaises(ValueError):
                store.add_batch(mat[:2], [1, -1])
            with self.assertRaises(ValueError):
                store.add_batch(mat[:2], np.array([1, -1], dtype=np.int64))
            self.assertEqual(store.count, 505)

    def test_add_batch_matches_individual_adds(self) -> None:
        rng = np.random.default_rng(2)
        mat = rng.standard_normal((300, 5)).astype(np.float32)
        q = rng.standard_normal(5).astype(np.float32)
        with VecStore(dim=5) as a, VecStore(dim=5) as b:
            a.add_batch(mat)
            for row in mat:
                b.add(row)
            for metric in Metric:
                self.assertEqual(a.search(q, 10, metric), b.search(q, 10, metric))

    def test_update(self) -> None:
        with VecStore(dim=3) as store:
            store.add_batch([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            store.update(1, [1.0, 0.0, 0.0], bitmask=1 << 63)
            self.assertEqual(store.get_vector(1), [1.0, 0.0, 0.0])
            self.assertEqual(store.get_mask(1), 1 << 63)
            hits = store.search([1.0, 0.0, 0.0], top_k=2, metric=Metric.COSINE, required_mask=1 << 63)
            self.assertEqual(hits, [SearchResult(1, 1.0)])
            with self.assertRaises(IndexError):
                store.update(2, [0.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                store.update(0, [0.0, 0.0])

    def test_parallel_search_is_identical(self) -> None:
        rng = np.random.default_rng(3)
        mat = rng.standard_normal((4001, 16)).astype(np.float32)
        mat[100:120] = mat[99]  # exact duplicates: ties must break by ID across chunks
        masks = rng.integers(0, 8, size=4001).astype(np.uint64)
        with VecStore(dim=16) as store:
            store.add_batch(mat, masks)
            for metric in Metric:
                for req, exc in ((0, 0), (1, 0), (1, 4)):
                    for q in (rng.standard_normal(16).astype(np.float32), mat[99]):
                        ref = store.search(q, 25, metric, req, exc)
                        for threads in (2, 3, 4, 7):
                            got = store.search(q, 25, metric, req, exc, num_threads=threads)
                            self.assertEqual(got, ref, f"{metric} req={req} exc={exc} t={threads}")
            # More threads than vectors and top_k larger than a chunk
            with VecStore(dim=2) as tiny:
                tiny.add_batch([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
                self.assertEqual(
                    tiny.search([1.0, 0.0], 3, num_threads=8), tiny.search([1.0, 0.0], 3)
                )
            with self.assertRaises(ValueError):
                store.search(mat[0], 5, num_threads=0)


class TestThreadSafety(unittest.TestCase):
    """Fix 07: concurrent add/search/close must never touch freed memory."""

    def test_concurrent_adds_and_searches(self) -> None:
        rng = np.random.default_rng(4)
        dim = 32
        rows = rng.standard_normal((6000, dim)).astype(np.float32)
        errors: list[BaseException] = []
        stop = threading.Event()

        with VecStore(dim=dim, capacity=1) as store:  # capacity 1 => many reallocs
            store.add(rows[0])

            def reader() -> None:
                q = rows[1]
                try:
                    while not stop.is_set():
                        hits = store.search(q, 5, Metric.EUCLIDEAN)
                        assert 1 <= len(hits) <= 5
                        store.get_vector(0)
                        store.search(q, 5, Metric.COSINE, num_threads=2)
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            def writer() -> None:
                try:
                    for i in range(1, 3000):
                        store.add(rows[i])
                    store.add_batch(rows[3000:])
                    store.update(5, rows[0])
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            readers = [threading.Thread(target=reader) for _ in range(4)]
            w = threading.Thread(target=writer)
            for t in readers:
                t.start()
            w.start()
            w.join()
            stop.set()
            for t in readers:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(store.count, 6000)

    def test_close_while_searching(self) -> None:
        rng = np.random.default_rng(5)
        store = VecStore(dim=16)
        store.add_batch(rng.standard_normal((20000, 16)).astype(np.float32))
        q = rng.standard_normal(16).astype(np.float32)
        outcomes: list[str] = []
        lock = threading.Lock()

        def reader() -> None:
            while True:
                try:
                    store.search(q, 10)
                except ValueError:
                    with lock:
                        outcomes.append("closed")
                    return

        threads = [threading.Thread(target=reader) for _ in range(4)]
        for t in threads:
            t.start()
        store.close()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(outcomes, ["closed"] * 4)
        self.assertTrue(store.closed)


class TestVbinIO(unittest.TestCase):
    """Fixes 05/06: portable byte order and strict size validation."""

    def test_file_bytes_are_little_endian(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "le.vbin"
            with VecStore(dim=2) as store:
                store.add([1.0, -2.0], bitmask=0x0102030405060708)
                store.save(path)
            self.assertEqual(path.read_bytes(), _vbin_bytes(2, [[1.0, -2.0]], [0x0102030405060708]))

    def test_header_count_above_uint32_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.vbin"
            path.write_bytes(b"VCOR" + struct.pack("<IQQ", 1, 1, 1 << 32))
            with self.assertRaises(ValueError):
                VecStore.load(path)

    @unittest.skipIf(not hasattr(os, "mkfifo"), "requires POSIX named pipes")
    def test_non_seekable_input_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "pipe.vbin"
            os.mkfifo(fifo)
            payload = _vbin_bytes(2, [[1.0, 2.0]], [0])

            def feed() -> None:
                try:
                    with open(fifo, "wb") as fh:
                        fh.write(payload)
                except BrokenPipeError:
                    pass

            t = threading.Thread(target=feed)
            t.start()
            with self.assertRaises(ValueError):
                VecStore.load(fifo)
            t.join(timeout=10)


if __name__ == "__main__":
    unittest.main()
