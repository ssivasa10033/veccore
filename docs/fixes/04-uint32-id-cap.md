# Fix 04: result IDs could silently wrap past 2³²

**Severity:** latent bug
**Files:** `include/veccore.h`, `src/veccore.c`, `python/veccore.py`, `tests/test_core.c`, `tests/test_review_fixes.py`, `Makefile`

## Problem

`SearchResult.id` is a `uint32_t`, but the store's `count` is a `size_t` and nothing capped it. Past 4,294,967,295 vectors, `(uint32_t)i` in the search loop would wrap: vector #4,294,967,296 would be reported as ID 0, with no error.

## Fix

The store now has a documented hard limit:

```c
#ifndef VECCORE_MAX_COUNT
    #define VECCORE_MAX_COUNT ((size_t)UINT32_MAX)
#endif
```

- `vec_create` rejects an explicit `capacity` above the limit.
- `vec_add` / `vec_add_batch` return `-1` if the add would exceed it. The check is overflow-safe: `n > MAX - count`.
- `vec_reserve` never grows capacity past it.
- `vec_load` rejects headers with `count > VECCORE_MAX_COUNT` before allocating anything.
- Python raises `RuntimeError("VecStore is full ...")` before calling C.

I capped the count rather than widening IDs to 64 bits because widening would change the `SearchResult` layout. That breaks the ABI and the Python `ctypes.Structure`, and doubles the result size, all for a limit (16 GiB of 1-D vectors at minimum) this in-memory brute-force design will never reach.

## Tests

Filling 4 billion vectors in a unit test isn't practical, so the limit can be overridden at compile time **for tests only**:

- `make test-limits` rebuilds the library and tests with `-DVECCORE_MAX_COUNT=40 -DVECCORE_LIMIT_TEST`. `test_count_limit` then checks:
  - `vec_create(41, …)` fails
  - a batch that would overshoot by one is rejected and changes nothing
  - a batch that exactly fills the store succeeds
  - the 41st `vec_add` fails
  - capacity never exceeds 40
  - a saved 40-vector file loads, and a 41-vector file is rejected
- In the normal build, `test_count_limit` checks that a header claiming `UINT32_MAX + 1` vectors is rejected. Python `test_header_count_above_uint32_rejected` checks the same through the wrapper.
- CI runs `make test-limits`.
