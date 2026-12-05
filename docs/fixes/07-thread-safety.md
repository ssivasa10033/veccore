# Fix 07: concurrent add + search was a use-after-free

**Severity:** memory-safety bug (Python), undocumented contract (C)
**Files:** `python/veccore.py`, `include/veccore.h`, `tests/test_review_fixes.py`, `Makefile`, `.github/workflows/ci.yml`

## Problem

`ctypes` releases the GIL during every C call, so Python threads really do run `vec_search` and `vec_add` at the same time. `vec_add` may `realloc` the data buffer, and a search running concurrently keeps reading the **old, freed** buffer. `close()` on one thread while another searches has the same problem. None of this was documented, in C or in Python.

### Evidence

I ran the new stress test (4 reader threads searching while a writer grows a store from capacity 1 to 6,000 vectors) against an AddressSanitizer build of the library, with the wrapper's lock disabled:

```
==454==ERROR: AddressSanitizer: heap-use-after-free on address 0x7f531eb07114
```

With the lock enabled, the same run is clean. Note that the test passes *without* ASan even when the lock is missing, because freed memory usually still holds the old data. That's why the ASan target below matters.

## Fix

**C: document the contract** (no locking added; the C library stays dependency-free). From the header:

> Any number of threads may call the read-only functions (`vec_count`, `vec_capacity`, `vec_dim`, `vec_get_vector`, `vec_get_mask`, `vec_search`, `vec_search_range`, `vec_blend`, `vec_save`) on the same store concurrently. `vec_add`, `vec_add_batch`, `vec_update` and `vec_destroy` must not overlap with ANY other call on the same store.

**Python: enforce it.** `VecStore` now owns a small writer-preferring reader/writer lock (`_RWLock`, built on `threading.Condition`):

- **Shared (read):** `search`, `blend`, `get_vector`, `get_mask`, `save`, `count`/`capacity`/`dim`. Searches still run in parallel.
- **Exclusive (write):** `add`, `add_batch`, `update`, `close`. These wait for in-flight reads, and new readers wait behind a pending writer, so writers can't starve.
- The "is it closed?" check happens *inside* the lock, so a `close()` racing with a `search()` produces a clean `ValueError("Operation on closed VecStore")` rather than a dangling pointer.
- The lock is never taken twice on one thread. The parallel search in [fix 09](09-batch-insert-update-parallel-search.md) holds a single read lock while its worker threads call C.

**Cost:** about 2 µs per call (1-vector search went from 6.5 µs to 8.6 µs). That's under 0.5% of a 50k-vector query.

## Tests

- `TestThreadSafety.test_concurrent_adds_and_searches`: 4 readers (single- and multi-threaded searches plus `get_vector`) run against a writer doing 3,000 adds, a 3,000-row batch and an update. Asserts no errors and the right final count.
- `TestThreadSafety.test_close_while_searching`: 4 threads search in a loop while the main thread closes the store. Every thread must exit with `ValueError`; nothing may crash.
- **New target** `make test-python-asan` runs the Python suites against `build/libveccore_asan.so` with `LD_PRELOAD=libasan.so`. This is what turns a silent race into a hard failure. CI runs it.
