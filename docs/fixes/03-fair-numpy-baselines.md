# Fix 03: benchmarks compared against a weak NumPy baseline

**Severity:** credibility / methodology
**Files:** `benchmarks/bench_search.py`, `scripts/plot_benchmarks.py`, `docs/charts/*.png`, `README.md`

## Problem

The README's headline, "up to 3.55x faster than single-threaded NumPy", came from the L2 baseline:

```python
diffs = sub_mat - query                                  # allocates a full N x D matrix per query
scores = np.sqrt(np.einsum("ij,ij->i", diffs, diffs))    # sqrt on all N rows
```

Nobody tuning NumPy would write that. The standard approach caches ‖x‖² once and ranks by ‖x‖² − 2·x·q, which is a single SGEMV.

The baselines were also uneven in the other direction. NumPy cosine got cached row norms, while VecCore recomputed them every query (see [fix 02](02-cached-cosine-norms.md)).

Measured before any fixes (50k × 64D, 1 thread):

| | ms/query |
| :--- | ---: |
| VecCore L2 | 0.559 |
| NumPy L2, repo baseline (difference matrix) | 2.315 |
| NumPy L2, cached ‖x‖² + one SGEMV | 0.616 |

The real gap was about 1.1x, not 3.55x.

## Fix

`numpy_search()` is now the fastest reasonable single-threaded NumPy implementation. Everything a NumPy user would cache is built once in `NumpyPrepared`, outside the timed region:

- **Cosine:** row-normalized matrix, so each query is `Xn @ (q/‖q‖)`.
- **L2:** squared row norms, so each query is `‖x‖² − 2·(X @ q)`. The best `k + 8` are then re-scored exactly, so reported distances match VecCore's.
- **Dot:** `X @ q`.
- **Filtered queries** are timed with two strategies and the faster is reported: `gather` (copy matching rows, score those) and `mask` (score every row, knock out non-matching ones). The tables show which one won.
- Both strategies are parity-checked against VecCore (same IDs, scores within 1e-4) before timing.
- The dataset is loaded with `add_batch` (setup only, not timed).

The table output no longer bolds every VecCore number. "vs. NumPy" is shown as-is, including values below 1.00x.

`scripts/plot_benchmarks.py` was updated to match:

- The hard-coded "VecCore Beats NumPy 1T Across Every Scale" title and the "x faster" badges that were green regardless of value are gone. Badges are green only when VecCore actually wins, and they say "slower" otherwise.
- The chart title comes from `--env-label` instead of a fixed CPU name.
- The default data is now the new measured medians.

## Results

Median of 3 runs × 150 queries on a 2-vCPU Xeon VM (full tables in the README):

- **Unfiltered:** parity with NumPy (0.73x at 1k because of FFI overhead; 1.00–1.09x at 50k).
- **Filtered ~10%:** VecCore is 1.09x (1k) to 1.46x (50k) faster for cosine, and 1.26–1.73x across metrics at 50k.

That's a smaller headline than before, but it holds up against a properly tuned baseline. The filtered-search advantage is real and explainable: mask test and scoring happen in one pass, with no row copy.

On a Ryzen 9 5900X (Docker/WSL2) NumPy is faster on unfiltered queries; see the README for current numbers.

## Follow-up for you

These numbers are from a cloud VM. Re-run on your own machine and regenerate the charts:

```bash
python3 benchmarks/bench_search.py --queries 150 --json build/bench.json
python3 scripts/plot_benchmarks.py --json build/bench.json --env-label "Ryzen 9 5900X, GCC 14"
```
