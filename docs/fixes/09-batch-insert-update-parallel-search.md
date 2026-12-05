# Fix 09: scope gaps (batch insert, update, parallel search)

**Severity:** missing features
**Files:** `include/veccore.h`, `src/veccore.c`, `python/veccore.py`, `benchmarks/bench_search.py`, tests

## Problem

The review flagged that the engine:

1. had no batch insert, so loading data from Python meant one FFI call per row;
2. had no way to modify a stored vector;
3. was strictly single-threaded;
4. is exact brute force, with no approximate index and no delete.

## Fix

### 1. Batch insert: `vec_add_batch` / `VecStore.add_batch`

```c
int vec_add_batch(VecStore* store, const float* vectors, const uint64_t* bitmasks, size_t n);
```

- Row-major `n × dim` input. `bitmasks` may be `NULL`, meaning all zeros.
- **All-or-nothing:** validates every value (finite, count limit, overflow) before touching the store, then grows buffers **once** (`vec_reserve` jumps straight to the needed capacity instead of doubling repeatedly).
- `vec_add` is now a one-row call to `vec_add_batch`, so there's a single insert path.
- Python `add_batch(vectors, bitmasks=None) -> range` takes an `(n, dim)` NumPy array (zero-copy when C-contiguous `float32`) or a list of rows, plus a NumPy `uint64` array or a list for masks. It returns the range of new IDs.

| 200,000 × 64D insert from Python | Time |
| :--- | ---: |
| `for row in X: store.add(row)` | 1,590 ms |
| `store.add_batch(X)` | **57 ms** (28x) |

### 2. In-place update: `vec_update` / `VecStore.update`

```c
int vec_update(VecStore* store, size_t index, const float* vector, uint64_t bitmask);
```

This overwrites the vector and mask and recomputes the cached norm. IDs stay stable. It uses `memmove`, so passing a pointer from `vec_get_vector` for the same slot is safe.

### 3. Parallel search: `vec_search_range` + `search(..., num_threads=N)`

```c
size_t vec_search_range(const VecStore*, const float* query, uint64_t req, uint64_t exc,
                        MetricType, size_t begin, size_t end, size_t top_k, SearchResult* out);
```

- `vec_search` is now `vec_search_range(…, 0, count, …)`. The range variant is read-only, so threads can each scan a disjoint slice.
- I did the threading in the Python wrapper rather than in C, which keeps the C library free of pthreads and Win32 thread dependencies. `search(..., num_threads=N)`:
  - splits `[0, count)` into N contiguous ranges;
  - scans them on a shared `ThreadPoolExecutor` (ctypes releases the GIL, so they really run in parallel);
  - merges with the same total order as the C heap (NaN last, then score, then ascending ID).
- Results are **identical** to single-threaded search, ties included.
- C callers can use `vec_search_range` with their own threads the same way.

| Cosine top-10, 64D, 2-vCPU VM | `num_threads=1` | `num_threads=2` |
| :--- | ---: | ---: |
| 50,000 vectors | 0.97 ms | 0.90 ms |
| 1,000,000 vectors | 37.1 ms | **19.8 ms** |

At small sizes, thread hand-off costs about as much as the scan saves. The docstring says it pays off from roughly 100k+ vectors.

### 4. Not implemented: approximate index (HNSW/IVF) and delete

These are design decisions, not fixes. I left them out and documented the limits in the README's "What it is, and what it isn't" table:

- **Approximate index.** HNSW or IVF is a project in itself (graph construction, recall tuning, its own persistence format). Brute force is the right baseline to have first, and the README gives a size guideline: ~37 ms per query at 1M × 64D on one core.
- **Delete.** The simplest correct design is a tombstone bit per vector that search skips, plus a `.vbin` v2 that stores it or compacts on save (compacting would renumber IDs). That's a format change, so it deserves its own decision rather than being folded into a review fix.

## Tests

- **C** `test_add_batch_and_update`: `n=0` no-op, `NULL` handling, a 1,000-row batch from capacity 16, `NULL` masks, update bounds and semantics.
- **C** `test_search_range_merge`: invalid ranges return 0. For all three metrics, with and without a filter, four uneven chunks merged with the reference comparator equal the full search bit-for-bit, including duplicate rows that tie across chunk boundaries.
- **Python** `TestBatchUpdateParallel`: NumPy and list inputs, mask validation (negative, wrong length), `add_batch` equals repeated `add`, update, and parallel search identical to sequential for 2/3/4/7 threads, three filter modes and all metrics, plus more threads than vectors.
