# Fix 01: NaN scores ranked first; non-finite input accepted

**Severity:** bug (wrong results)
**Files:** `src/veccore.c`, `include/veccore.h`, `python/veccore.py`, `tests/test_core.c`, `tests/test_review_fixes.py`

## Problem

`result_is_better()` compared scores with `>` / `<`. Every comparison involving NaN is false, so a NaN score was neither better nor worse than anything. Once a NaN entered the bounded heap it was never evicted, and after the final heapsort it surfaced at **rank #1**. That happened for every metric, including L2, where "best" means *smallest*.

Nothing stopped NaN or Inf from getting in. `vec_add`, `vec_load` and queries all accepted non-finite values.

### Reproduction (before)

```python
s = VecStore(dim=2)
s.add([1.0, 0.0]); s.add([float("nan"), 0.0]); s.add([0.9, 0.1])
s.search([1.0, 0.0], top_k=3, metric=Metric.EUCLIDEAN)
# [SearchResult(id=1, score=nan), SearchResult(id=0, score=0.0), ...]   <- NaN is "closest"
s.search([float("nan"), 1.0], top_k=3)
# three NaN scores, no error
```

## Fix

Two layers.

**1. Keep non-finite values out.** This is the root cause.

- `vec_add`, `vec_add_batch` and `vec_update` return `-1` if any component is NaN or ±Inf. The store is left unchanged, and a batch is rejected as a whole.
- `vec_search` / `vec_search_range` return `0` for a non-finite query.
- `vec_load` rejects `.vbin` files whose payload contains a non-finite float.
- The Python wrapper turns those C failures into a clear `ValueError("... contains NaN or Inf ...")`. It only inspects the vector *after* C has rejected it (or returned no hits), so normal calls pay no extra cost. The check runs on the converted `float32` buffer, which catches values like `1e39` that are finite as Python floats but overflow to `inf` in `float32`.

**2. Make the ranking a strict total order anyway.** Finite but huge inputs can still overflow inside a kernel. For example, cosine of `[3e38, 3e38]` is `inf/inf = NaN`, and `3e38·3e38 + 3e38·(−3e38)` is `inf − inf = NaN`. The comparator now ranks every NaN below every number:

```c
static inline bool result_is_better(SearchResult a, SearchResult b, bool higher_is_better) {
    if (higher_is_better) {                    /* fast path: two ordinary compares */
        if (a.score > b.score) return true;
        if (a.score < b.score) return false;
    } else {
        if (a.score < b.score) return true;
        if (a.score > b.score) return false;
    }
    /* only reached for equal scores or when a NaN is involved */
    const bool a_nan = isnan(a.score), b_nan = isnan(b.score);
    if (a_nan != b_nan) return b_nan;          /* the non-NaN one wins */
    return a.id < b.id;                        /* deterministic tie-break */
}
```

The ordinary compares come first, so the common case costs the same as before. The NaN checks only run on ties and NaNs.

## Tests

- **C** `test_non_finite_inputs_rejected`: NaN/±Inf rejected by add, batch (all-or-nothing, no realloc), update and search. A `.vbin` containing NaN fails to load.
- **C** `test_nan_scores_rank_last`: overflow-generated NaN ranks last for cosine and dot, and `top_k=1` never returns it. A randomized 300-row store with ~1/7 NaN-producing rows is checked against a reference sort.
- **Python** `TestNonFiniteInputs`: `ValueError` for lists, NumPy arrays and `1e39`. NaN never ranks first. NaN `.vbin` payloads are rejected.

## Behaviour change

Code that used to insert NaN/Inf now gets an error. That's intentional: those vectors could only produce meaningless rankings.
