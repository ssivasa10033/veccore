#include "veccore.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VEC_DEFAULT_CAPACITY 16U

/*
 * .vbin v1 binary layout (little-endian, 24-byte unpadded header):
 *   [0..3]   4 bytes  magic   : ASCII "VCOR"
 *   [4..7]   4 bytes  version : uint32_t (1)
 *   [8..15]  8 bytes  dim     : uint64_t (> 0)
 *   [16..23] 8 bytes  count   : uint64_t (>= 0)
 *   [24 .. 24 + count*dim*4 - 1] : contiguous IEEE-754 float[count * dim]
 *   [24 + count*dim*4 .. EOF]    : contiguous uint64_t[count] bitmasks
 */
#define VEC_VBIN_MAGIC_LEN   4U
#define VEC_VBIN_VERSION     1U
#define VEC_VBIN_HEADER_SIZE 24U

static const uint8_t VEC_VBIN_MAGIC[VEC_VBIN_MAGIC_LEN] = { 'V', 'C', 'O', 'R' };

_Static_assert(sizeof(float) == 4U, "VecCore .vbin requires 32-bit float");
_Static_assert(sizeof(uint32_t) == 4U, "VecCore .vbin requires 32-bit uint32_t");
_Static_assert(sizeof(uint64_t) == 8U, "VecCore .vbin requires 64-bit uint64_t");

struct VecStore {
    float*    data;     /* Contiguous flat buffer: capacity * dim floats */
    uint64_t* masks;    /* Contiguous bitmask array: capacity entries */
    size_t    count;    /* Number of vectors currently stored */
    size_t    capacity; /* Allocated vector capacity */
    size_t    dim;      /* Dimensionality of each vector */
};

/**
 * Safely compute byte sizes for the data and mask buffers, checking for size_t overflow.
 * Returns 0 on success, or -1 if any multiplication would overflow.
 */
static int vec_compute_buffer_sizes(
    size_t  capacity,
    size_t  dim,
    size_t* out_data_bytes,
    size_t* out_mask_bytes
) {
    if (capacity == 0 || dim == 0) {
        return -1;
    }
    if (capacity > SIZE_MAX / dim) {
        return -1;
    }

    size_t total_floats = capacity * dim;
    if (total_floats > SIZE_MAX / sizeof(float)) {
        return -1;
    }
    if (capacity > SIZE_MAX / sizeof(uint64_t)) {
        return -1;
    }

    *out_data_bytes = total_floats * sizeof(float);
    *out_mask_bytes = capacity * sizeof(uint64_t);
    return 0;
}

/**
 * Double the backing capacity of `store` using temporary pointers for realloc
 * so that original buffers are never leaked or left dangling on allocation failure.
 */
static int vec_grow(VecStore* store) {
    size_t new_capacity = 0;
    if (store->capacity == 0) {
        new_capacity = VEC_DEFAULT_CAPACITY;
    } else {
        if (store->capacity > SIZE_MAX / 2U) {
            return -1;
        }
        new_capacity = store->capacity * 2U;
    }

    size_t new_data_bytes = 0;
    size_t new_mask_bytes = 0;
    if (vec_compute_buffer_sizes(new_capacity, store->dim, &new_data_bytes, &new_mask_bytes) != 0) {
        return -1;
    }

    float* new_data = (float*)realloc(store->data, new_data_bytes);
    if (new_data == NULL) {
        return -1;
    }
    /* Commit new_data immediately: the old store->data may have been moved/freed by realloc. */
    store->data = new_data;

    uint64_t* new_masks = (uint64_t*)realloc(store->masks, new_mask_bytes);
    if (new_masks == NULL) {
        /* store->capacity stays unchanged; store remains valid and free of leaks. */
        return -1;
    }
    store->masks    = new_masks;
    store->capacity = new_capacity;
    return 0;
}

VecStore* vec_create(size_t capacity, size_t dim) {
    if (dim == 0) {
        return NULL;
    }

    size_t initial_capacity = (capacity == 0) ? VEC_DEFAULT_CAPACITY : capacity;
    size_t data_bytes       = 0;
    size_t mask_bytes       = 0;
    if (vec_compute_buffer_sizes(initial_capacity, dim, &data_bytes, &mask_bytes) != 0) {
        return NULL;
    }

    VecStore* store = (VecStore*)malloc(sizeof(VecStore));
    if (store == NULL) {
        return NULL;
    }

    store->data = (float*)malloc(data_bytes);
    if (store->data == NULL) {
        free(store);
        return NULL;
    }

    store->masks = (uint64_t*)malloc(mask_bytes);
    if (store->masks == NULL) {
        free(store->data);
        free(store);
        return NULL;
    }

    store->count    = 0;
    store->capacity = initial_capacity;
    store->dim      = dim;
    return store;
}

void vec_destroy(VecStore* store) {
    if (store == NULL) {
        return;
    }
    free(store->data);
    free(store->masks);
    free(store);
}

int vec_add(VecStore* store, const float* vector, uint64_t bitmask) {
    if (store == NULL || vector == NULL) {
        return -1;
    }

    if (store->count == store->capacity) {
        if (vec_grow(store) != 0) {
            return -1;
        }
    }

    memcpy(&store->data[store->count * store->dim], vector, store->dim * sizeof(float));
    store->masks[store->count] = bitmask;
    store->count++;
    return 0;
}

size_t vec_count(const VecStore* store) {
    return (store != NULL) ? store->count : 0;
}

size_t vec_capacity(const VecStore* store) {
    return (store != NULL) ? store->capacity : 0;
}

size_t vec_dim(const VecStore* store) {
    return (store != NULL) ? store->dim : 0;
}

const float* vec_get_vector(const VecStore* store, size_t index) {
    if (store == NULL || index >= store->count) {
        return NULL;
    }
    return &store->data[index * store->dim];
}

int vec_get_mask(const VecStore* store, size_t index, uint64_t* out_mask) {
    if (store == NULL || out_mask == NULL || index >= store->count) {
        return -1;
    }
    *out_mask = store->masks[index];
    return 0;
}

/* ---- Binary I/O (.vbin v1) ---- */

static void write_u32_le(uint8_t* dst, uint32_t val) {
    dst[0] = (uint8_t)(val & 0xFFU);
    dst[1] = (uint8_t)((val >> 8U) & 0xFFU);
    dst[2] = (uint8_t)((val >> 16U) & 0xFFU);
    dst[3] = (uint8_t)((val >> 24U) & 0xFFU);
}

static void write_u64_le(uint8_t* dst, uint64_t val) {
    for (size_t i = 0; i < 8U; i++) {
        dst[i] = (uint8_t)((val >> (8U * i)) & 0xFFULL);
    }
}

static uint32_t read_u32_le(const uint8_t* src) {
    return ((uint32_t)src[0])
         | ((uint32_t)src[1] << 8U)
         | ((uint32_t)src[2] << 16U)
         | ((uint32_t)src[3] << 24U);
}

static uint64_t read_u64_le(const uint8_t* src) {
    uint64_t val = 0;
    for (size_t i = 0; i < 8U; i++) {
        val |= ((uint64_t)src[i]) << (8U * i);
    }
    return val;
}

int vec_save(const VecStore* store, const char* path) {
    if (store == NULL || path == NULL || store->dim == 0) {
        return -1;
    }

    FILE* fp = fopen(path, "wb");
    if (fp == NULL) {
        return -1;
    }

    uint8_t header[VEC_VBIN_HEADER_SIZE];
    memcpy(header, VEC_VBIN_MAGIC, VEC_VBIN_MAGIC_LEN);
    write_u32_le(header + 4U, VEC_VBIN_VERSION);
    write_u64_le(header + 8U, (uint64_t)store->dim);
    write_u64_le(header + 16U, (uint64_t)store->count);

    if (fwrite(header, 1U, sizeof(header), fp) != sizeof(header)) {
        goto fail;
    }

    if (store->count > 0) {
        size_t total_floats = store->count * store->dim;
        if (fwrite(store->data, sizeof(float), total_floats, fp) != total_floats) {
            goto fail;
        }
        if (fwrite(store->masks, sizeof(uint64_t), store->count, fp) != store->count) {
            goto fail;
        }
    }

    if (fclose(fp) != 0) {
        return -1;
    }
    return 0;

fail:
    fclose(fp);
    return -1;
}

VecStore* vec_load(const char* path) {
    if (path == NULL) {
        return NULL;
    }

    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }

    VecStore* store = NULL;

    uint8_t header[VEC_VBIN_HEADER_SIZE];
    if (fread(header, 1U, sizeof(header), fp) != sizeof(header)) {
        goto fail;
    }

    if (memcmp(header, VEC_VBIN_MAGIC, VEC_VBIN_MAGIC_LEN) != 0) {
        goto fail;
    }

    uint32_t version = read_u32_le(header + 4U);
    if (version != VEC_VBIN_VERSION) {
        goto fail;
    }

    uint64_t dim_u64   = read_u64_le(header + 8U);
    uint64_t count_u64 = read_u64_le(header + 16U);
    if (dim_u64 == 0) {
        goto fail;
    }

#if SIZE_MAX < UINT64_MAX
    if (dim_u64 > (uint64_t)SIZE_MAX || count_u64 > (uint64_t)SIZE_MAX) {
        goto fail;
    }
#endif

    size_t dim        = (size_t)dim_u64;
    size_t count      = (size_t)count_u64;
    size_t data_bytes = 0;
    size_t mask_bytes = 0;

    if (count > 0) {
        if (vec_compute_buffer_sizes(count, dim, &data_bytes, &mask_bytes) != 0) {
            goto fail;
        }
    }

    if (data_bytes > SIZE_MAX - VEC_VBIN_HEADER_SIZE) {
        goto fail;
    }
    size_t header_plus_data = VEC_VBIN_HEADER_SIZE + data_bytes;
    if (mask_bytes > SIZE_MAX - header_plus_data) {
        goto fail;
    }
    size_t expected_file_bytes = header_plus_data + mask_bytes;

    /*
     * Pre-validate exact file size before allocating heap buffers. This rejects
     * truncated files, trailing garbage, and corrupted headers claiming huge
     * counts/dims without risking an OOM allocation abort under ASan.
     */
    if (fseek(fp, 0, SEEK_END) == 0) {
        long file_size = ftell(fp);
        if (file_size < 0 || (size_t)file_size != expected_file_bytes) {
            goto fail;
        }
        if (fseek(fp, (long)VEC_VBIN_HEADER_SIZE, SEEK_SET) != 0) {
            goto fail;
        }
    }

    /* For count == 0, vec_create(0, dim) allocates default capacity for future adds. */
    store = vec_create(count, dim);
    if (store == NULL) {
        goto fail;
    }

    if (count > 0) {
        size_t total_floats = count * dim;
        if (fread(store->data, sizeof(float), total_floats, fp) != total_floats) {
            goto fail;
        }
        if (fread(store->masks, sizeof(uint64_t), count, fp) != count) {
            goto fail;
        }
        store->count = count;
    }

    /* Defense-in-depth: ensure exact EOF with no trailing garbage or stream error. */
    uint8_t extra = 0;
    if (fread(&extra, 1U, 1U, fp) != 0 || ferror(fp)) {
        goto fail;
    }

    if (fclose(fp) != 0) {
        vec_destroy(store);
        return NULL;
    }
    return store;

fail:
    vec_destroy(store);
    fclose(fp);
    return NULL;
}

/* ---- Similarity & Distance Kernels (8-Lane IEEE-754 Safe SIMD Kernels) ---- */

/*
 * Internal read-only `restrict` kernels accumulate into 8 independent float32
 * lanes. Because each lane preserves strict IEEE-754 summation order without
 * reassociating across lanes, GCC/Clang's SLP vectorizer emits native SIMD
 * (AVX2/SSE/NEON) FMA instructions under `-O3 -march=native -fno-math-errno`
 * without requiring `-ffast-math` (keeping NaN/Inf/isfinite() intact).
 */
static float dot_kernel(const float* restrict a, const float* restrict b, size_t dim) {
    float  acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    size_t j      = 0;

    for (; j + 7U < dim; j += 8U) {
        for (size_t lane = 0; lane < 8U; lane++) {
            acc[lane] += a[j + lane] * b[j + lane];
        }
    }

    float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
              + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; j < dim; j++) {
        sum += a[j] * b[j];
    }
    return sum;
}

static float l2_sq_kernel(const float* restrict a, const float* restrict b, size_t dim) {
    float  acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    size_t j      = 0;

    for (; j + 7U < dim; j += 8U) {
        for (size_t lane = 0; lane < 8U; lane++) {
            float diff = a[j + lane] - b[j + lane];
            acc[lane] += diff * diff;
        }
    }

    float sum_sq = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                 + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; j < dim; j++) {
        float diff = a[j] - b[j];
        sum_sq += diff * diff;
    }
    return sum_sq;
}

static float cosine_with_query_norm_kernel(
    const float* restrict query,
    const float* restrict candidate,
    size_t                dim,
    float                 query_norm
) {
    if (query_norm == 0.0f) {
        return 0.0f;
    }

    /*
     * Loop-fissioned two-pass design: calling dot_kernel() separately for (query . candidate)
     * and (candidate . candidate) keeps each 8-lane reduction within available SIMD registers
     * without spilling to stack, while `candidate` stays hot in L1 cache for the second pass.
     */
    float dot       = dot_kernel(query, candidate, dim);
    float norm_b_sq = dot_kernel(candidate, candidate, dim);

    if (norm_b_sq == 0.0f) {
        return 0.0f;
    }

    float denom = query_norm * sqrtf(norm_b_sq);
    if (denom == 0.0f) {
        return 0.0f;
    }

    float sim = dot / denom;
    if (sim > 1.0f) {
        sim = 1.0f;
    } else if (sim < -1.0f) {
        sim = -1.0f;
    }
    return sim;
}

static float dot_search_kernel(
    const float* restrict query,
    const float* restrict candidate,
    size_t                dim,
    float                 query_norm
) {
    (void)query_norm;
    return dot_kernel(query, candidate, dim);
}

static float l2_sq_search_kernel(
    const float* restrict query,
    const float* restrict candidate,
    size_t                dim,
    float                 query_norm
) {
    (void)query_norm;
    return l2_sq_kernel(query, candidate, dim);
}

typedef float (*SearchKernelFn)(
    const float* restrict query,
    const float* restrict candidate,
    size_t                dim,
    float                 query_norm
);

float vec_dot_product(const float* a, const float* b, size_t dim) {
    if (a == NULL || b == NULL || dim == 0) {
        return 0.0f;
    }
    return dot_kernel(a, b, dim);
}

float vec_cosine_similarity(const float* a, const float* b, size_t dim) {
    if (a == NULL || b == NULL || dim == 0) {
        return 0.0f;
    }

    float norm_a_sq = dot_kernel(a, a, dim);
    if (norm_a_sq == 0.0f) {
        return 0.0f;
    }

    return cosine_with_query_norm_kernel(a, b, dim, sqrtf(norm_a_sq));
}

float vec_euclidean_distance(const float* a, const float* b, size_t dim) {
    if (a == NULL || b == NULL || dim == 0) {
        return 0.0f;
    }
    return sqrtf(l2_sq_kernel(a, b, dim));
}

/* ---- Top-K In-Place Bounded Heap Helpers ---- */

/**
 * Return true if candidate `a` outranks `b` under the active metric ordering.
 * Ties in score are broken deterministically by ascending vector ID.
 */
static bool result_is_better(SearchResult a, SearchResult b, bool higher_is_better) {
    if (a.score != b.score) {
        return higher_is_better ? (a.score > b.score) : (a.score < b.score);
    }
    return a.id < b.id;
}

/**
 * Restore the bounded heap invariant moving upward so that the WORST candidate
 * in the current Top-K sits at index 0 (min-heap for similarity, max-heap for L2).
 */
static void heap_sift_up(SearchResult* heap, size_t idx, bool higher_is_better) {
    while (idx > 0) {
        size_t parent = (idx - 1U) / 2U;
        if (result_is_better(heap[parent], heap[idx], higher_is_better)) {
            SearchResult tmp = heap[parent];
            heap[parent]     = heap[idx];
            heap[idx]        = tmp;
            idx              = parent;
        } else {
            break;
        }
    }
}

/**
 * Restore the bounded heap invariant moving downward so that the WORST candidate
 * in `heap[0 .. size-1]` sits at index 0.
 */
static void heap_sift_down(SearchResult* heap, size_t size, size_t idx, bool higher_is_better) {
    for (;;) {
        size_t left = 2U * idx + 1U;
        if (left >= size) {
            break;
        }

        size_t worst = idx;
        if (result_is_better(heap[worst], heap[left], higher_is_better)) {
            worst = left;
        }

        size_t right = left + 1U;
        if (right < size && result_is_better(heap[worst], heap[right], higher_is_better)) {
            worst = right;
        }

        if (worst == idx) {
            break;
        }

        SearchResult tmp = heap[idx];
        heap[idx]        = heap[worst];
        heap[worst]      = tmp;
        idx              = worst;
    }
}

/* ---- Core Search ---- */

size_t vec_search(
    const VecStore* store,
    const float*    query,
    uint64_t        required_mask,
    uint64_t        excluded_mask,
    MetricType      metric,
    size_t          top_k,
    SearchResult*   out_results
) {
    if (store == NULL || query == NULL || out_results == NULL || top_k == 0 || store->count == 0) {
        return 0;
    }

    /* No item can simultaneously possess and lack the same bit. */
    if ((required_mask & excluded_mask) != 0ULL) {
        return 0;
    }

    /* Resolve internal static kernel function pointer once outside the hot loop. */
    SearchKernelFn kernel_fn        = NULL;
    bool           higher_is_better = true;
    float          query_norm       = 0.0f;
    switch (metric) {
        case METRIC_COSINE:
            kernel_fn        = cosine_with_query_norm_kernel;
            higher_is_better = true;
            query_norm       = sqrtf(dot_kernel(query, query, store->dim));
            break;
        case METRIC_EUCLIDEAN:
            /* Compare squared L2 in the scan loop; apply sqrtf() only to final Top-K hits. */
            kernel_fn        = l2_sq_search_kernel;
            higher_is_better = false;
            break;
        case METRIC_DOT:
            kernel_fn        = dot_search_kernel;
            higher_is_better = true;
            break;
        default:
            return 0;
    }

    /* Hoist invariant struct fields into locals to prevent aliasing reloads per iteration. */
    const float* restrict    data  = store->data;
    const uint64_t* restrict masks = store->masks;
    const size_t             count = store->count;
    const size_t             dim   = store->dim;

    size_t found = 0;
    for (size_t i = 0; i < count; i++) {
        /* 64-bit bitwise pre-filter before any floating-point work. */
        uint64_t item_mask = masks[i];
        if ((item_mask & required_mask) != required_mask) {
            continue;
        }
        if ((item_mask & excluded_mask) != 0ULL) {
            continue;
        }

        float score = kernel_fn(query, &data[i * dim], dim, query_norm);
        SearchResult candidate = {
            .id    = (uint32_t)i,
            .score = score
        };

        if (found < top_k) {
            out_results[found] = candidate;
            heap_sift_up(out_results, found, higher_is_better);
            found++;
        } else if (result_is_better(candidate, out_results[0], higher_is_better)) {
            out_results[0] = candidate;
            heap_sift_down(out_results, found, 0, higher_is_better);
        }
    }

    /*
     * In-place heapsort: repeatedly move the current worst element from out_results[0]
     * to the tail out_results[end], leaving out_results[0 .. found-1] sorted in
     * descending relevance order (best match at index 0).
     */
    if (found > 1) {
        for (size_t end = found - 1; end > 0; end--) {
            SearchResult tmp = out_results[0];
            out_results[0]   = out_results[end];
            out_results[end] = tmp;
            heap_sift_down(out_results, end, 0, higher_is_better);
        }
    }

    if (metric == METRIC_EUCLIDEAN) {
        for (size_t i = 0; i < found; i++) {
            out_results[i].score = sqrtf(out_results[i].score);
        }
    }

    return found;
}

/* ---- Vector Arithmetic ---- */

int vec_blend(
    const VecStore* store,
    uint32_t        id_a,
    uint32_t        id_b,
    float           weight_a,
    float*          out_vector
) {
    if (store == NULL || out_vector == NULL) {
        return -1;
    }
    if ((size_t)id_a >= store->count || (size_t)id_b >= store->count) {
        return -1;
    }
    if (!isfinite(weight_a) || weight_a < 0.0f || weight_a > 1.0f) {
        return -1;
    }

    const float* vec_a    = &store->data[(size_t)id_a * store->dim];
    const float* vec_b    = &store->data[(size_t)id_b * store->dim];
    const float  weight_b = 1.0f - weight_a;

    for (size_t j = 0; j < store->dim; j++) {
        out_vector[j] = weight_a * vec_a[j] + weight_b * vec_b[j];
    }
    return 0;
}
