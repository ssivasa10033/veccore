#ifndef VECCORE_H
#define VECCORE_H

#include <stddef.h>
#include <stdint.h>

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
VecStore* vec_create(size_t capacity, size_t dim);

/**
 * Free all memory owned by `store`. Passing NULL is a safe no-op.
 */
void vec_destroy(VecStore* store);

/* ---- Read-Only Inspection ---- */

/**
 * Return the number of vectors currently stored (0 if `store == NULL`).
 */
size_t vec_count(const VecStore* store);

/**
 * Return the currently allocated vector capacity (0 if `store == NULL`).
 */
size_t vec_capacity(const VecStore* store);

/**
 * Return the vector dimensionality (0 if `store == NULL`).
 */
size_t vec_dim(const VecStore* store);

/**
 * Return a read-only pointer to the `dim` floats of vector `index`,
 * or NULL if `store == NULL` or `index >= vec_count(store)`.
 * Note: the returned pointer may be invalidated by subsequent vec_add() calls.
 */
const float* vec_get_vector(const VecStore* store, size_t index);

/**
 * Write the 64-bit bitmask of vector `index` into `*out_mask`.
 * Returns 0 on success, or -1 if arguments are NULL or `index` is out of bounds.
 */
int vec_get_mask(const VecStore* store, size_t index, uint64_t* out_mask);

/* ---- Data Ingestion & Binary I/O ---- */

/**
 * Append a vector (of length `vec_dim(store)`) and its 64-bit attribute bitmask.
 * Automatically doubles internal buffers via realloc when full.
 * Returns 0 on success, or -1 on invalid arguments, overflow, or out-of-memory.
 */
int vec_add(VecStore* store, const float* vector, uint64_t bitmask);

/**
 * Serialize `store` to a `.vbin` binary file. Returns 0 on success, -1 on error.
 */
int vec_save(const VecStore* store, const char* filepath);

/**
 * Load a VecStore from a `.vbin` binary file. Returns NULL on error.
 */
VecStore* vec_load(const char* filepath);

/* ---- Core Search & Vector Arithmetic ---- */

/**
 * Find up to `top_k` vectors matching `required_mask` and excluding `excluded_mask`,
 * scored by `metric`, written in descending relevance order into `out_results`.
 * Returns the number of results written (<= top_k).
 */
size_t vec_search(
    const VecStore* store,
    const float*    query,
    uint64_t        required_mask,
    uint64_t        excluded_mask,
    MetricType      metric,
    size_t          top_k,
    SearchResult*   out_results
);

/**
 * Compute weighted linear blend: out_vector = weight_a * vec[id_a] + (1 - weight_a) * vec[id_b].
 * Returns 0 on success, or -1 on invalid arguments or out-of-bounds IDs.
 */
int vec_blend(
    const VecStore* store,
    uint32_t        id_a,
    uint32_t        id_b,
    float           weight_a,
    float*          out_vector
);

#endif /* VECCORE_H */
