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
 * Opaque handle to a contiguous in-memory vector store.
 * Internal layout is hidden in src/veccore.c to enforce encapsulation and ABI stability.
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
 * Function pointer type for vector similarity / distance kernels.
 */
typedef float (*MetricFn)(const float* a, const float* b, size_t dim);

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
 * Returns NULL if `dim == 0`, if allocation size overflows, or on out-of-memory.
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
 * Note: the returned pointer may be invalidated by subsequent vec_add() calls.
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
 * Returns 0 on success, or -1 on invalid arguments, overflow, or out-of-memory.
 */
VECCORE_API int vec_add(VecStore* store, const float* vector, uint64_t bitmask);

/**
 * Serialize `store` to a compact `.vbin` v1 binary file at `path`.
 * Layout (little-endian, 24-byte header):
 *   4B magic ("VCOR") | 4B uint32 version (1) | 8B uint64 dim | 8B uint64 count
 *   followed by `count * dim` float32 values and `count` uint64_t bitmasks.
 * Returns 0 on success, or -1 on NULL arguments or I/O failure.
 */
VECCORE_API int vec_save(const VecStore* store, const char* path);

/**
 * Load a VecStore from a `.vbin` v1 binary file at `path`.
 * Validates magic bytes, version, non-zero dim, overflow bounds, and exact file size
 * (rejecting both truncated files and trailing garbage bytes).
 * Supports empty stores (`count == 0`). Returns NULL on any I/O, format, or memory error.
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
 * Find up to `top_k` vectors matching all bits in `required_mask` and none of the bits
 * in `excluded_mask`, scored by `metric`, written in descending relevance order into
 * `out_results`:
 *   - METRIC_COSINE / METRIC_DOT: descending score (higher is better).
 *   - METRIC_EUCLIDEAN: ascending non-negative L2 distance (lower is better).
 * Score ties are broken deterministically by ascending vector `id`.
 * Returns the number of results written (<= top_k), or 0 on NULL/invalid inputs,
 * `top_k == 0`, empty store, or contradictory masks (`(required_mask & excluded_mask) != 0`).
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
