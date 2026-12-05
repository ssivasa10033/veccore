"""Python ctypes FFI wrapper for the VecCore C11 vector search engine."""

from __future__ import annotations

import ctypes
import errno
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple, Sequence

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - optional runtime fallback
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

__all__ = [
    "Metric",
    "SearchResult",
    "VecStore",
    "VectorEngine",
    "load_library",
]

_UINT64_MAX = (1 << 64) - 1
_MAX_COUNT = (1 << 32) - 1  # VECCORE_MAX_COUNT: result IDs are uint32_t
_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
_UINT64_PTR = ctypes.POINTER(ctypes.c_uint64)


class Metric(IntEnum):
    """Distance / similarity metrics matching `MetricType` in `include/veccore.h`."""

    COSINE = 0
    EUCLIDEAN = 1
    DOT = 2


class SearchResult(NamedTuple):
    """Single ranked search hit returned by `VecStore.search()`."""

    id: int
    score: float


class _CSearchResult(ctypes.Structure):
    """C ABI layout matching `typedef struct { uint32_t id; float score; } SearchResult;`."""

    _fields_ = [
        ("id", ctypes.c_uint32),
        ("score", ctypes.c_float),
    ]


_SEARCH_RESULT_PTR = ctypes.POINTER(_CSearchResult)


def _default_lib_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libveccore.dylib",)
    if sys.platform == "win32":
        return ("veccore.dll", "libveccore.dll")
    return ("libveccore.so", "libveccore.dylib")


def _resolve_library_path(lib_path: str | os.PathLike[str] | None = None) -> Path:
    if lib_path is not None:
        resolved = Path(lib_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                errno.ENOENT,
                f"VecCore shared library not found: {resolved}",
                str(resolved),
            )
        return resolved

    env_path = os.environ.get("VECCORE_LIB_PATH")
    if env_path:
        resolved = Path(env_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                errno.ENOENT,
                f"VECCORE_LIB_PATH does not point to a file: {resolved}",
                str(resolved),
            )
        return resolved

    repo_root = Path(__file__).resolve().parent.parent
    search_dirs = (repo_root, Path.cwd())
    candidates: list[Path] = []
    for directory in search_dirs:
        for name in _default_lib_names():
            candidate = directory / name
            candidates.append(candidate)
            if candidate.is_file():
                return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        errno.ENOENT,
        f"Could not locate VecCore shared library (searched: {searched}). Run `make shared` first.",
    )


def _configure_library_bindings(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind explicit argtypes and restype for every exported VecCore C function.

    Without explicit signatures, ctypes defaults arguments and return values to
    32-bit `c_int`, which truncates 64-bit `VecStore*` pointers on 64-bit platforms
    and causes immediate segmentation faults.
    """
    # Lifecycle
    lib.vec_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.vec_create.restype = ctypes.c_void_p

    lib.vec_destroy.argtypes = [ctypes.c_void_p]
    lib.vec_destroy.restype = None

    # Read-only inspection
    lib.vec_count.argtypes = [ctypes.c_void_p]
    lib.vec_count.restype = ctypes.c_size_t

    lib.vec_capacity.argtypes = [ctypes.c_void_p]
    lib.vec_capacity.restype = ctypes.c_size_t

    lib.vec_dim.argtypes = [ctypes.c_void_p]
    lib.vec_dim.restype = ctypes.c_size_t

    lib.vec_get_vector.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.vec_get_vector.restype = _FLOAT_PTR

    lib.vec_get_mask.argtypes = [ctypes.c_void_p, ctypes.c_size_t, _UINT64_PTR]
    lib.vec_get_mask.restype = ctypes.c_int

    # Data ingestion & binary I/O
    lib.vec_add.argtypes = [ctypes.c_void_p, _FLOAT_PTR, ctypes.c_uint64]
    lib.vec_add.restype = ctypes.c_int

    lib.vec_add_batch.argtypes = [ctypes.c_void_p, _FLOAT_PTR, _UINT64_PTR, ctypes.c_size_t]
    lib.vec_add_batch.restype = ctypes.c_int

    lib.vec_update.argtypes = [ctypes.c_void_p, ctypes.c_size_t, _FLOAT_PTR, ctypes.c_uint64]
    lib.vec_update.restype = ctypes.c_int

    lib.vec_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.vec_save.restype = ctypes.c_int

    lib.vec_load.argtypes = [ctypes.c_char_p]
    lib.vec_load.restype = ctypes.c_void_p

    # Similarity & distance kernels
    lib.vec_dot_product.argtypes = [_FLOAT_PTR, _FLOAT_PTR, ctypes.c_size_t]
    lib.vec_dot_product.restype = ctypes.c_float

    lib.vec_cosine_similarity.argtypes = [_FLOAT_PTR, _FLOAT_PTR, ctypes.c_size_t]
    lib.vec_cosine_similarity.restype = ctypes.c_float

    lib.vec_euclidean_distance.argtypes = [_FLOAT_PTR, _FLOAT_PTR, ctypes.c_size_t]
    lib.vec_euclidean_distance.restype = ctypes.c_float

    # Core search
    lib.vec_search.argtypes = [
        ctypes.c_void_p,
        _FLOAT_PTR,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_size_t,
        _SEARCH_RESULT_PTR,
    ]
    lib.vec_search.restype = ctypes.c_size_t

    lib.vec_search_range.argtypes = [
        ctypes.c_void_p,
        _FLOAT_PTR,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _SEARCH_RESULT_PTR,
    ]
    lib.vec_search_range.restype = ctypes.c_size_t

    # Vector arithmetic
    lib.vec_blend.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        _FLOAT_PTR,
    ]
    lib.vec_blend.restype = ctypes.c_int

    return lib


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_library(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Load and bind `libveccore` once per resolved path."""
    resolved = _resolve_library_path(lib_path)
    lib = _LIB_CACHE.get(resolved)
    if lib is None:
        lib = _configure_library_bindings(ctypes.CDLL(str(resolved)))
        _LIB_CACHE[resolved] = lib
    return lib


def _validate_non_bool_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _validate_uint64(value: Any, name: str) -> int:
    val = _validate_non_bool_int(value, name)
    if val < 0 or val > _UINT64_MAX:
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {val}")
    return val


def _encode_path(path: str | os.PathLike[str]) -> tuple[str, bytes]:
    fs_path = os.fspath(path)
    if not isinstance(fs_path, str):
        raise TypeError(f"path must be a str or PathLike[str], got {type(fs_path).__name__}")
    encoded = os.fsencode(fs_path)
    if b"\x00" in encoded:
        raise ValueError("path must not contain embedded NUL bytes")
    return fs_path, encoded


def _prepare_float32_buffer(
    vector: Sequence[float] | Any,
    expected_dim: int,
) -> tuple[Any, ctypes.POINTER(ctypes.c_float)]:
    """Convert a 1-D vector into a contiguous float32 buffer and C pointer.

    Returns `(owner_obj, c_float_ptr)`. Callers MUST keep `owner_obj` bound to a
    local variable for the full duration of the C call so Python cannot garbage-
    collect the underlying memory while C is dereferencing `c_float_ptr`.
    """
    if _HAS_NUMPY and isinstance(vector, np.ndarray):
        if vector.ndim != 1:
            raise ValueError(
                f"Expected a 1-D vector of length {expected_dim}, got array with shape {vector.shape}"
            )
        if vector.shape[0] != expected_dim:
            raise ValueError(
                f"Vector dimension mismatch: expected {expected_dim}, got {vector.shape[0]}"
            )
        # Zero-copy fast path when `vector` is already C-contiguous native float32.
        arr = np.ascontiguousarray(vector, dtype=np.float32)
        return arr, arr.ctypes.data_as(_FLOAT_PTR)

    if isinstance(vector, (str, bytes, bytearray)):
        raise TypeError("Vector must be a sequence of numbers, not str/bytes")

    if not isinstance(vector, (list, tuple)):
        try:
            vector = tuple(vector)
        except TypeError as exc:
            raise TypeError(
                "Vector must be a 1-D NumPy array or sequence of floats"
            ) from exc

    if len(vector) != expected_dim:
        raise ValueError(
            f"Vector dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )

    buf = (ctypes.c_float * expected_dim)(*vector)
    return buf, ctypes.cast(buf, _FLOAT_PTR)


def _is_all_finite(owner: Any) -> bool:
    """True if a buffer from `_prepare_float32_*` holds only finite float32 values.

    Finiteness is enforced in C (vec_add/vec_add_batch/vec_update return -1, vec_search
    returns 0). Python only calls this after C has rejected or returned nothing, to raise
    a precise ValueError, so the common path pays nothing. The check runs on the float32
    buffer: 1e39 is a finite double that overflows to inf as float32.
    """
    if _HAS_NUMPY and isinstance(owner, np.ndarray):
        return bool(np.isfinite(owner).all())
    return all(math.isfinite(x) for x in owner)


_NON_FINITE_MSG = "contains NaN or Inf; all components must be finite"


def _prepare_float32_matrix(
    vectors: Any,
    expected_dim: int,
) -> tuple[Any, ctypes.POINTER(ctypes.c_float), int]:
    """Convert an (n, dim) matrix into a contiguous float32 buffer: `(owner, ptr, n)`."""
    if _HAS_NUMPY and isinstance(vectors, np.ndarray):
        if vectors.ndim != 2 or vectors.shape[1] != expected_dim:
            raise ValueError(
                f"Expected a 2-D array of shape (n, {expected_dim}), got shape {vectors.shape}"
            )
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        return arr, arr.ctypes.data_as(_FLOAT_PTR), int(arr.shape[0])

    if isinstance(vectors, (str, bytes, bytearray)):
        raise TypeError("vectors must be a 2-D NumPy array or a sequence of vectors")
    rows = list(vectors)
    flat: list[float] = []
    for i, row in enumerate(rows):
        if isinstance(row, (str, bytes, bytearray)):
            raise TypeError("Each vector must be a sequence of numbers, not str/bytes")
        row_t = tuple(row)
        if len(row_t) != expected_dim:
            raise ValueError(
                f"Vector {i} dimension mismatch: expected {expected_dim}, got {len(row_t)}"
            )
        flat.extend(row_t)
    n = len(rows)
    buf = (ctypes.c_float * max(1, n * expected_dim))(*flat)
    return buf, ctypes.cast(buf, _FLOAT_PTR), n


class _RWLock:
    """Writer-preferring reader/writer lock.

    Searches and other read-only calls share the lock (ctypes releases the GIL, so they
    really run in parallel); add/update/close take it exclusively, because vec_add may
    realloc the C buffers out from under a concurrent search. Not reentrant: the
    wrapper never acquires it twice on the same thread.
    """

    __slots__ = ("_cond", "_readers", "_writer", "_writers_waiting")

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0

    def acquire_read(self) -> None:
        with self._cond:
            while self._writer or self._writers_waiting:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        with self._cond:
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_write(self) -> None:
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer or self._readers:
                    self._cond.wait()
            finally:
                self._writers_waiting -= 1
            self._writer = True

    def release_write(self) -> None:
        with self._cond:
            self._writer = False
            self._cond.notify_all()


_EXECUTORS: dict[int, ThreadPoolExecutor] = {}
_EXECUTORS_LOCK = threading.Lock()


def _get_executor(workers: int) -> ThreadPoolExecutor:
    with _EXECUTORS_LOCK:
        pool = _EXECUTORS.get(workers)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="veccore")
            _EXECUTORS[workers] = pool
        return pool


class VecStore:
    """Pythonic wrapper around an opaque C `VecStore*` handle.

    Supports deterministic cleanup via context manager (`with VecStore(...) as store:`),
    explicit `close()`, and `__del__` fallback with double-free protection.

    Thread safety: every method may be called from any thread. Read-only operations
    (search, blend, get_*, save, len) run concurrently; add/add_batch/update/close wait
    for in-flight reads and run exclusively, so a search can never see buffers that a
    concurrent add reallocated or that close() freed.
    """

    def __init__(
        self,
        dim: int,
        capacity: int = 0,
        *,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        # Initialize handle before any operation that can raise so __del__ is always safe.
        self._ptr: int | None = None
        self._lib: ctypes.CDLL | None = None
        self._lock = _RWLock()

        dim_val = _validate_non_bool_int(dim, "dim")
        cap_val = _validate_non_bool_int(capacity, "capacity")
        if dim_val <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim_val}")
        if cap_val < 0:
            raise ValueError(f"capacity must be a non-negative integer, got {cap_val}")

        lib = load_library(lib_path)
        ptr = lib.vec_create(cap_val, dim_val)
        if ptr is None:
            raise MemoryError(
                f"Failed to allocate VecStore (dim={dim_val}, capacity={cap_val})"
            )

        self._lib = lib
        self._ptr = ptr

    @classmethod
    def _from_ptr(cls, ptr: int, lib: ctypes.CDLL) -> VecStore:
        instance = cls.__new__(cls)
        instance._lock = _RWLock()
        instance._lib = lib
        instance._ptr = ptr
        return instance

    def _require_open(self) -> tuple[int, ctypes.CDLL]:
        """Return `(ptr, lib)`; call only while holding the read or write lock."""
        ptr = self._ptr
        lib = self._lib
        if ptr is None or lib is None:
            raise ValueError("Operation on closed VecStore")
        return ptr, lib

    @property
    def closed(self) -> bool:
        """Return True if the underlying C store has been destroyed."""
        return self._ptr is None

    def _read_size(self, fn_name: str) -> int:
        self._lock.acquire_read()
        try:
            ptr, lib = self._require_open()
            return int(getattr(lib, fn_name)(ptr))
        finally:
            self._lock.release_read()

    @property
    def count(self) -> int:
        """Number of vectors currently stored."""
        return self._read_size("vec_count")

    @property
    def capacity(self) -> int:
        """Currently allocated vector capacity."""
        return self._read_size("vec_capacity")

    @property
    def dim(self) -> int:
        """Vector dimensionality."""
        return self._read_size("vec_dim")

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        if self._ptr is None or self._lib is None:
            return "VecStore(closed)"
        try:
            return f"VecStore(dim={self.dim}, count={self.count}, capacity={self.capacity})"
        except ValueError:
            return "VecStore(closed)"

    def __enter__(self) -> VecStore:
        self._lock.acquire_read()
        try:
            self._require_open()
        finally:
            self._lock.release_read()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Free the underlying C `VecStore*` handle. Safe to call multiple times.

        Waits for in-flight operations on other threads to finish first.
        """
        lock = getattr(self, "_lock", None)
        if lock is None:  # __init__ failed before the lock existed
            return
        lock.acquire_write()
        try:
            ptr = getattr(self, "_ptr", None)
            lib = getattr(self, "_lib", None)
            if ptr is not None:
                self._ptr = None
                if lib is not None:
                    lib.vec_destroy(ptr)
        finally:
            lock.release_write()

    def __del__(self) -> None:
        self.close()

    def add(self, vector: Sequence[float] | Any, bitmask: int = 0) -> int:
        """Append a dense float32 vector and 64-bit bitmask; return its 0-based ID.

        Raises ValueError for NaN/Inf components or a dimension mismatch.
        """
        mask_val = _validate_uint64(bitmask, "bitmask")
        self._lock.acquire_write()
        try:
            ptr, lib = self._require_open()
            expected_dim = int(lib.vec_dim(ptr))
            # Bind `arr_owner` locally so the backing buffer cannot be GC'd during vec_add().
            arr_owner, vec_ptr = _prepare_float32_buffer(vector, expected_dim)
            if int(lib.vec_count(ptr)) >= _MAX_COUNT:
                raise RuntimeError(f"VecStore is full ({_MAX_COUNT} vectors)")
            rc = lib.vec_add(ptr, vec_ptr, mask_val)
            if rc != 0:
                if not _is_all_finite(arr_owner):
                    raise ValueError(f"Vector {_NON_FINITE_MSG}")
                raise RuntimeError("vec_add failed (out of memory)")
            return int(lib.vec_count(ptr)) - 1
        finally:
            self._lock.release_write()

    def add_batch(
        self,
        vectors: Any,
        bitmasks: Sequence[int] | Any | None = None,
    ) -> range:
        """Append many vectors in one C call; return the range of their new IDs.

        `vectors` is an (n, dim) NumPy array (zero-copy when C-contiguous float32) or a
        sequence of length-`dim` sequences. `bitmasks` is None (all zero), or n ints / a
        uint64 NumPy array. All-or-nothing: on error nothing is added.
        """
        self._lock.acquire_write()
        try:
            ptr, lib = self._require_open()
            expected_dim = int(lib.vec_dim(ptr))
            mat_owner, mat_ptr, n = _prepare_float32_matrix(vectors, expected_dim)

            mask_owner: Any = None
            mask_ptr: Any = None
            if bitmasks is not None:
                if _HAS_NUMPY and isinstance(bitmasks, np.ndarray):
                    if bitmasks.ndim != 1 or bitmasks.shape[0] != n:
                        raise ValueError(f"bitmasks must have shape ({n},), got {bitmasks.shape}")
                    if bitmasks.dtype.kind not in "ui":
                        raise TypeError(f"bitmasks must be an integer array, got {bitmasks.dtype}")
                    if bitmasks.dtype.kind == "i" and bitmasks.size and int(bitmasks.min()) < 0:
                        raise ValueError("bitmasks must be non-negative")
                    mask_owner = np.ascontiguousarray(bitmasks, dtype=np.uint64)
                    mask_ptr = mask_owner.ctypes.data_as(_UINT64_PTR)
                else:
                    masks = [_validate_uint64(m, "bitmask") for m in bitmasks]
                    if len(masks) != n:
                        raise ValueError(f"Expected {n} bitmasks, got {len(masks)}")
                    mask_owner = (ctypes.c_uint64 * max(1, n))(*masks)
                    mask_ptr = ctypes.cast(mask_owner, _UINT64_PTR)

            start = int(lib.vec_count(ptr))
            if n > _MAX_COUNT - start:
                raise RuntimeError(f"Batch of {n} would exceed {_MAX_COUNT} vectors")
            if n == 0:
                return range(start, start)
            rc = lib.vec_add_batch(ptr, mat_ptr, mask_ptr, n)
            _ = mask_owner
            if rc != 0:
                if not _is_all_finite(mat_owner):
                    raise ValueError(f"Batch {_NON_FINITE_MSG}")
                raise RuntimeError("vec_add_batch failed (out of memory)")
            return range(start, start + n)
        finally:
            self._lock.release_write()

    def update(self, index: int, vector: Sequence[float] | Any, bitmask: int = 0) -> None:
        """Overwrite vector `index` and its bitmask in place (IDs stay stable)."""
        idx = _validate_non_bool_int(index, "index")
        mask_val = _validate_uint64(bitmask, "bitmask")
        self._lock.acquire_write()
        try:
            ptr, lib = self._require_open()
            current_count = int(lib.vec_count(ptr))
            if idx < 0 or idx >= current_count:
                raise IndexError(f"Vector index {idx} out of range (count={current_count})")
            arr_owner, vec_ptr = _prepare_float32_buffer(vector, int(lib.vec_dim(ptr)))
            rc = lib.vec_update(ptr, idx, vec_ptr, mask_val)
            if rc != 0:
                if not _is_all_finite(arr_owner):
                    raise ValueError(f"Vector {_NON_FINITE_MSG}")
                raise RuntimeError(f"vec_update failed for index {idx}")
        finally:
            self._lock.release_write()

    def get_vector(self, index: int) -> list[float]:
        """Return a Python list copy of vector `index` (safe across subsequent reallocs)."""
        idx = _validate_non_bool_int(index, "index")
        self._lock.acquire_read()
        try:
            ptr, lib = self._require_open()
            current_count = int(lib.vec_count(ptr))
            if idx < 0 or idx >= current_count:
                raise IndexError(f"Vector index {idx} out of range (count={current_count})")

            raw_ptr = lib.vec_get_vector(ptr, idx)
            if not raw_ptr:
                raise IndexError(f"Vector index {idx} out of range")
            expected_dim = int(lib.vec_dim(ptr))
            return [float(raw_ptr[j]) for j in range(expected_dim)]
        finally:
            self._lock.release_read()

    def get_mask(self, index: int) -> int:
        """Return the 64-bit attribute bitmask for vector `index`."""
        idx = _validate_non_bool_int(index, "index")
        self._lock.acquire_read()
        try:
            ptr, lib = self._require_open()
            current_count = int(lib.vec_count(ptr))
            if idx < 0 or idx >= current_count:
                raise IndexError(f"Vector index {idx} out of range (count={current_count})")

            out_mask = ctypes.c_uint64(0)
            rc = lib.vec_get_mask(ptr, idx, ctypes.byref(out_mask))
            if rc != 0:
                raise IndexError(f"Vector index {idx} out of range")
            return int(out_mask.value)
        finally:
            self._lock.release_read()

    def search(
        self,
        query: Sequence[float] | Any,
        top_k: int = 10,
        metric: Metric = Metric.COSINE,
        required_mask: int = 0,
        excluded_mask: int = 0,
        *,
        num_threads: int = 1,
    ) -> list[SearchResult]:
        """Run an exact Top-K similarity/distance search with optional bitmask filtering.

        With `num_threads > 1` the store is split into contiguous ID ranges that are
        scanned in parallel (ctypes releases the GIL) and merged; results are identical
        to the single-threaded search. Worth it only for large stores (roughly 100k+
        vectors); below that, thread hand-off costs more than the scan.

        Raises ValueError for a NaN/Inf query.
        """
        k_val = _validate_non_bool_int(top_k, "top_k")
        if k_val < 0:
            raise ValueError(f"top_k must be non-negative, got {k_val}")

        if isinstance(metric, bool) or not isinstance(metric, Metric):
            raise ValueError(
                f"metric must be a Metric enum member (COSINE, EUCLIDEAN, DOT), got {metric!r}"
            )

        req_val = _validate_uint64(required_mask, "required_mask")
        exc_val = _validate_uint64(excluded_mask, "excluded_mask")
        threads = _validate_non_bool_int(num_threads, "num_threads")
        if threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {threads}")

        self._lock.acquire_read()
        try:
            ptr, lib = self._require_open()
            expected_dim = int(lib.vec_dim(ptr))
            # Bind `arr_owner` locally so the backing buffer stays alive across vec_search().
            arr_owner, query_ptr = _prepare_float32_buffer(query, expected_dim)

            current_count = int(lib.vec_count(ptr))
            if k_val == 0 or current_count == 0 or (req_val & exc_val) != 0:
                return []

            alloc_k = min(k_val, current_count)
            chunks = min(threads, current_count)
            if chunks == 1:
                out_buf = (_CSearchResult * alloc_k)()
                found = lib.vec_search(
                    ptr, query_ptr, req_val, exc_val, int(metric), alloc_k, out_buf
                )
                if found == 0 and not _is_all_finite(arr_owner):
                    raise ValueError(f"Query {_NON_FINITE_MSG}")
                return [
                    SearchResult(id=int(out_buf[i].id), score=float(out_buf[i].score))
                    for i in range(found)
                ]

            bounds = [current_count * c // chunks for c in range(chunks + 1)]

            def scan(c: int) -> list[SearchResult]:
                begin, end = bounds[c], bounds[c + 1]
                k_local = min(alloc_k, end - begin)
                buf = (_CSearchResult * k_local)()
                n = lib.vec_search_range(
                    ptr, query_ptr, req_val, exc_val, int(metric), begin, end, k_local, buf
                )
                return [SearchResult(int(buf[i].id), float(buf[i].score)) for i in range(n)]

            # The read lock is held for the whole fan-out, so workers need no locking.
            merged: list[SearchResult] = []
            for part in _get_executor(chunks).map(scan, range(chunks)):
                merged.extend(part)
            if not merged and not _is_all_finite(arr_owner):
                raise ValueError(f"Query {_NON_FINITE_MSG}")

            # Same total order as the C heap: NaN last, then score, then ascending ID.
            if metric == Metric.EUCLIDEAN:
                merged.sort(key=lambda r: (math.isnan(r.score), r.score, r.id))
            else:
                merged.sort(key=lambda r: (math.isnan(r.score), -r.score, r.id))
            return merged[:alloc_k]
        finally:
            self._lock.release_read()

    def blend(self, id_a: int, id_b: int, weight_a: float = 0.5) -> list[float]:
        """Compute weighted convex linear blend of vectors `id_a` and `id_b`.

        Computes `weight_a * vec[id_a] + (1.0 - weight_a) * vec[id_b]` inside C.
        Requires finite `weight_a` in [0.0, 1.0].
        """
        idx_a = _validate_non_bool_int(id_a, "id_a")
        idx_b = _validate_non_bool_int(id_b, "id_b")
        if isinstance(weight_a, bool) or not isinstance(weight_a, (int, float)):
            raise TypeError(f"weight_a must be a float, got {type(weight_a).__name__}")
        w = float(weight_a)
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise ValueError(f"weight_a must be a finite float in [0.0, 1.0], got {weight_a!r}")

        self._lock.acquire_read()
        try:
            ptr, lib = self._require_open()
            current_count = int(lib.vec_count(ptr))
            if idx_a < 0 or idx_a >= current_count:
                raise IndexError(f"Vector index id_a={idx_a} out of range (count={current_count})")
            if idx_b < 0 or idx_b >= current_count:
                raise IndexError(f"Vector index id_b={idx_b} out of range (count={current_count})")

            expected_dim = int(lib.vec_dim(ptr))
            out_buf = (ctypes.c_float * expected_dim)()
            rc = lib.vec_blend(ptr, idx_a, idx_b, w, out_buf)
            if rc != 0:
                raise RuntimeError(
                    f"vec_blend failed for id_a={idx_a}, id_b={idx_b}, weight_a={w}"
                )
            return [float(out_buf[j]) for j in range(expected_dim)]
        finally:
            self._lock.release_read()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Serialize the store to a `.vbin` binary file at `path`."""
        fs_path, encoded = _encode_path(path)
        self._lock.acquire_read()
        try:
            ptr, lib = self._require_open()
            rc = lib.vec_save(ptr, encoded)
        finally:
            self._lock.release_read()
        if rc != 0:
            raise OSError(f"Failed to save VecStore to {fs_path!r}")

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> VecStore:
        """Load a `VecStore` from a `.vbin` binary file at `path`.

        The file must be a regular (seekable) file; corrupted, truncated, oversized or
        non-finite data raises ValueError.
        """
        fs_path, encoded = _encode_path(path)
        lib = load_library(lib_path)
        ptr = lib.vec_load(encoded)
        if ptr is None:
            if not os.path.exists(fs_path):
                raise FileNotFoundError(
                    errno.ENOENT,
                    os.strerror(errno.ENOENT),
                    fs_path,
                )
            if os.path.isdir(fs_path):
                raise IsADirectoryError(
                    errno.EISDIR,
                    os.strerror(errno.EISDIR),
                    fs_path,
                )
            raise ValueError(
                f"Failed to load VecStore from {fs_path!r}: invalid, corrupted, "
                "non-seekable, or non-finite .vbin file"
            )
        return cls._from_ptr(ptr, lib)


# Backwards-friendly PRD alias
VectorEngine = VecStore
