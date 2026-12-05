#ifndef VECCORE_H
#define VECCORE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
    #ifdef VECCORE_BUILDING_DLL
        #define VECCORE_API __declspec(dllexport)
    #else
        #define VECCORE_API
    #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
    #define VECCORE_API __attribute__((visibility("default")))
#else
    #define VECCORE_API
#endif

/**
 * Maximum number of vectors a single store can hold.
 *
 * Result IDs are `uint32_t`, so the store refuses to grow past UINT32_MAX vectors
 * instead of silently wrapping IDs. Overriding this at compile time is intended for
 * tests only (e.g. `-DVECCORE_MAX_COUNT=64`); the library and its callers must agree.
 */
#ifndef VECCORE_MAX_COUNT
    #define VECCORE_MAX_COUNT ((size_t)UINT32_MAX)
#endif

/**
 * Opaque handle to a contiguous in-memory vector store.
 * Internal layout is hidden in src/veccore.c.
 *
 * Thread safety: a VecStore has no internal locking.
 *   - Any number of threads may call the read-only functions (vec_count, vec_capacity,
 *     vec_dim, vec_get_vector, vec_get_mask, vec_search, vec_search_range, vec_blend,
 *     vec_save) on the same store concurrently.
 *   - vec_add, vec_add_batch, vec_update and vec_destroy modify or free the store and
 *     must not overlap with ANY other call on the same store. vec_add/vec_add_batch may
 *     realloc the internal buffers, so a concurrent search would read freed memory.
 *   The Python wrapper (python/veccore.py) enforces these rules with a reader/writer lock.
 *
 * Numeric inputs: every stored vector and every query must contain only finite values
 * (no NaN or +/-Inf). Functions that take vectors reject non-finite input.
 */
typedef struct VecStore VecStore;

/**
 * Supported similarity / distance metrics for vec_search().
 */
typedef enum {
    METRIC_COSINE    = 0,
    METRIC_EUCLIDEAN = 1,
    METRIC_DOT       = 2
} MetricType;

/**
 * Single ranked search hit returned by vec_search().
 */
typedef struct {
    uint32_t id;
    float    score;
} SearchResult;

/* ---- Lifecycle ---- */

/**
 * Allocate a new VecStore for dense float32 vectors of length `dim`.
 * If `capacity == 0`, a default initial capacity is allocated.
 * Returns NULL if `dim == 0`, if `capacity > VECCORE_MAX_COUNT`, if allocation size
 * overflows, or on out-of-memory.
 */
VECCORE_API VecStore* vec_create(size_t capacity, size_t dim);

/**
 * Free all memory owned by `store`. Passing NULL is a safe no-op.
 */
VECCORE_API void vec_destroy(VecStore* store);

/* ---- Read-Only Inspection ---- */

/**
 * Return the number of vectors currently stored (0 if `store == NULL`).
 */
VECCORE_API size_t vec_count(const VecStore* store);

/**
 * Return the currently allocated vector capacity (0 if `store == NULL`).
 */
VECCORE_API size_t vec_capacity(const VecStore* store);

/**
 * Return the vector dimensionality (0 if `store == NULL`).
 */
VECCORE_API size_t vec_dim(const VecStore* store);

/**
 * Return a read-only pointer to the `dim` floats of vector `index`,
 * or NULL if `store == NULL` or `index >= vec_count(store)`.
 * Note: the returned pointer may be invalidated by subsequent vec_add()/vec_add_batch()
 * calls (realloc) and its contents change after vec_update() on the same index.
 */
VECCORE_API const float* vec_get_vector(const VecStore* store, size_t index);

/**
 * Write the 64-bit bitmask of vector `index` into `*out_mask`.
 * Returns 0 on success, or -1 if arguments are NULL or `index` is out of bounds.
 */
VECCORE_API int vec_get_mask(const VecStore* store, size_t index, uint64_t* out_mask);

/* ---- Data Ingestion & Binary I/O ---- */

/**
 * Append a vector (of length `vec_dim(store)`) and its 64-bit attribute bitmask.
 * Automatically doubles internal buffers via realloc when full.
 * Returns 0 on success, or -1 on invalid arguments, a non-finite component (NaN/Inf),
 * a full store (`vec_count(store) == VECCORE_MAX_COUNT`), overflow, or out-of-memory.
 * On failure the store is unchanged.
 */
VECCORE_API int vec_add(VecStore* store, const float* vector, uint64_t bitmask);

/**
 * Append `n` vectors stored row-major in `vectors` (`n * vec_dim(store)` floats) with
 * their bitmasks in `bitmasks[0..n-1]`. `bitmasks` may be NULL, meaning all masks are 0.
 * Grows the buffers at most once. The batch is all-or-nothing: every vector is
 * validated first, and on any failure (NULL arguments with `n > 0`, a non-finite value,
 * exceeding VECCORE_MAX_COUNT, overflow, out-of-memory) the store is unchanged and -1
 * is returned. `n == 0` is a successful no-op. The new vectors get IDs
 * `[old_count, old_count + n)`.
 */
VECCORE_API int vec_add_batch(
    VecStore*       store,
    const float*    vectors,
    const uint64_t* bitmasks,
    size_t          n
);

/**
 * Overwrite vector `index` and its bitmask in place (IDs are stable).
 * Returns 0 on success, or -1 on NULL arguments, out-of-bounds `index`, or a
 * non-finite component. On failure the store is unchanged.
 */
VECCORE_API int vec_update(VecStore* store, size_t index, const float* vector, uint64_t bitmask);

/**
 * Serialize `store` to a compact `.vbin` v1 binary file at `path`.
 * Layout (every field little-endian, on every host):
 *   4B magic ("VCOR") | 4B uint32 version (1) | 8B uint64 dim | 8B uint64 count
 *   followed by `count * dim` IEEE-754 float32 values and `count` uint64 bitmasks.
 * Returns 0 on success, or -1 on NULL arguments or I/O failure.
 */
VECCORE_API int vec_save(const VecStore* store, const char* path);

/**
 * Load a VecStore from a `.vbin` v1 binary file at `path`.
 * Validates magic bytes, version, non-zero dim, `count <= VECCORE_MAX_COUNT`, overflow
 * bounds, exact file size (rejecting truncated files and trailing garbage) and that every
 * float is finite. `path` must be a regular, seekable file (pipes are rejected) so the
 * size can be checked before anything is allocated. Supports empty stores (`count == 0`).
 * Returns NULL on any I/O, format, or memory error.
 */
VECCORE_API VecStore* vec_load(const char* path);

/* ---- Similarity & Distance Kernels ---- */

/**
 * Compute the dot product sum(a[j] * b[j]).
 * Returns 0.0f if `a == NULL`, `b == NULL`, or `dim == 0`.
 */
VECCORE_API float vec_dot_product(const float* a, const float* b, size_t dim);

/**
 * Compute the cosine similarity (a . b) / (||a|| * ||b||) clamped to [-1.0f, 1.0f].
 * Returns 0.0f if either vector has zero norm, `a == NULL`, `b == NULL`, or `dim == 0`.
 */
VECCORE_API float vec_cosine_similarity(const float* a, const float* b, size_t dim);

/**
 * Compute the Euclidean (L2) distance sqrt(sum((a[j] - b[j])^2)) >= 0.0f.
 * Returns 0.0f if `a == NULL`, `b == NULL`, or `dim == 0`.
 */
VECCORE_API float vec_euclidean_distance(const float* a, const float* b, size_t dim);

/* ---- Core Search & Vector Arithmetic ---- */

/**
 * Exact (brute-force) Top-K search over every stored vector. Equivalent to
 * `vec_search_range(store, query, required_mask, excluded_mask, metric, 0,
 * vec_count(store), top_k, out_results)`.
 *
 * Finds up to `top_k` vectors matching all bits in `required_mask` and none of the bits
 * in `excluded_mask`, scored by `metric`, written in descending relevance order into
 * `out_results`:
 *   - METRIC_COSINE / METRIC_DOT: descending score (higher is better).
 *   - METRIC_EUCLIDEAN: ascending non-negative L2 distance (lower is better).
 * Score ties are broken deterministically by ascending vector `id`. A NaN score (which
 * can only arise from float overflow on extreme finite inputs) always ranks last.
 * Returns the number of results written (<= top_k), or 0 on NULL/invalid inputs,
 * a non-finite query, `top_k == 0`, empty store, or contradictory masks
 * (`(required_mask & excluded_mask) != 0`).
 */
VECCORE_API size_t vec_search(
    const VecStore* store,
    const float*    query,
    uint64_t        required_mask,
    uint64_t        excluded_mask,
    MetricType      metric,
    size_t          top_k,
    SearchResult*   out_results
);

/**
 * Same as vec_search() but only scans vector IDs in `[begin, end)`. Returned IDs are
 * global store IDs. Because it is read-only, several threads can each scan a disjoint
 * range of the same store and merge their Top-K lists (the Python wrapper's
 * `search(..., num_threads=N)` does exactly this). Returns 0 if `begin > end` or
 * `end > vec_count(store)`, plus every condition that makes vec_search() return 0.
 */
VECCORE_API size_t vec_search_range(
    const VecStore* store,
    const float*    query,
    uint64_t        required_mask,
    uint64_t        excluded_mask,
    MetricType      metric,
    size_t          begin,
    size_t          end,
    size_t          top_k,
    SearchResult*   out_results
);

/**
 * Compute weighted convex linear blend:
 *   out_vector = weight_a * vec[id_a] + (1.0f - weight_a) * vec[id_b].
 * Requires finite `weight_a` in [0.0f, 1.0f] and valid vector IDs `< vec_count(store)`.
 * Returns 0 on success, or -1 on NULL arguments, out-of-bounds IDs, or invalid `weight_a`.
 */
VECCORE_API int vec_blend(
    const VecStore* store,
    uint32_t        id_a,
    uint32_t        id_b,
    float           weight_a,
    float*          out_vector
);

#endif /* VECCORE_H */
