# Fix 02: cosine recomputed every stored vector's norm on every query

**Severity:** performance
**Files:** `src/veccore.c`

## Problem

For cosine search, `cosine_with_query_norm_kernel()` ran `dot_kernel(query, candidate)` **and** `dot_kernel(candidate, candidate)` for every candidate on every query. The second pass recomputes ‖x‖, which never changes, so cosine did about twice the arithmetic of dot or L2.

The old README presented the two-pass "loop fission" as an optimization. It was faster than a fused loop that spilled registers, but the better answer is to skip the second pass altogether.

## Fix

- `struct VecStore` gains `float* norms`, one cached L2 norm per vector (4 bytes per vector, +6% memory at 64-D).
- Norms are computed in `vec_add_batch` (and therefore `vec_add`), `vec_update` and `vec_load`. `vec_reserve()` grows the norm buffer alongside data and masks with the same leak-free, commit-as-you-go `realloc` pattern.
- The cosine kernel is now a single dot-product pass:

```c
static inline float cosine_search_kernel(const float* restrict query, const float* restrict candidate,
                                         size_t dim, float query_norm, float candidate_norm) {
    if (query_norm == 0.0f || candidate_norm == 0.0f) return 0.0f;
    return cosine_from_parts(dot_kernel(query, candidate, dim), query_norm, candidate_norm);
}
```

- `vec_cosine_similarity()` and the search kernel share `l2_norm()` and `cosine_from_parts()`, so search scores stay **bit-identical** to the standalone function. A test asserts this.
- While profiling, I also replaced the per-candidate function-pointer call with one specialized loop per metric (`VEC_SCAN_LOOP` macro), so each kernel is inlined into its scan. That's what brought L2 and dot back to their original speed after the extra `norms[i]` argument was added.
- The `.vbin` format is unchanged. Norms are derived data and are rebuilt on load.

## Results

Native C, 50,000 × 64D, top-10, best of 5 runs on a noisy 2-vCPU VM:

| | Before | After |
| :--- | ---: | ---: |
| Cosine, unfiltered | 0.901 ms | **0.576 ms** (1.56x) |
| Cosine, filtered ~10% | 0.240 ms | **0.175 ms** (1.37x) |
| L2, unfiltered | 0.535 ms | 0.549 ms (within noise) |
| Dot, unfiltered | 0.518 ms | 0.530 ms (within noise) |

Through Python at 50k on that VM, cosine went from ~1.04 ms to ~0.64 ms. Before the fix, VecCore cosine ran at about 0.6x the speed of NumPy with pre-normalized rows (0.98 ms vs 0.61 ms); on that VM it reached parity.

On a Ryzen 9 5900X (Docker/WSL2) NumPy is faster on unfiltered queries; see the README for current numbers.

## Tests

- **C** `test_cached_norms_match_standalone`: search scores are bit-equal to `vec_cosine_similarity` after batch adds, single adds, updates (including zero↔non-zero vectors and an update whose input pointer aliases the slot), and a save/load round trip. Uses odd `dim=37` to cover the SIMD tail.
