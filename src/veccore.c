/* 64-bit file offsets (fseeko/ftello) on POSIX; must precede every system header. */
#if !defined(_WIN32)
    #ifndef _POSIX_C_SOURCE
        #define _POSIX_C_SOURCE 200809L
    #endif
    #ifndef _FILE_OFFSET_BITS
        #define _FILE_OFFSET_BITS 64
    #endif
#endif

#include "veccore.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
    #include <sys/types.h>
#endif

#define VEC_DEFAULT_CAPACITY 16U

/*
 * .vbin v1 binary layout (every field little-endian, unpadded 24-byte header):
 *   [0..3]   4 bytes  magic   : ASCII "VCOR"
 *   [4..7]   4 bytes  version : uint32_t (1)
 *   [8..15]  8 bytes  dim     : uint64_t (> 0)
 *   [16..23] 8 bytes  count   : uint64_t (<= VECCORE_MAX_COUNT)
 *   [24 .. 24 + count*dim*4 - 1] : IEEE-754 float32[count * dim], little-endian
 *   [24 + count*dim*4 .. EOF]    : uint64_t[count] bitmasks, little-endian
 */
#define VEC_VBIN_MAGIC_LEN   4U
#define VEC_VBIN_VERSION     1U
#define VEC_VBIN_HEADER_SIZE 24U
#define VEC_IO_CHUNK_BYTES   4096U

static const uint8_t VEC_VBIN_MAGIC[VEC_VBIN_MAGIC_LEN] = { 'V', 'C', 'O', 'R' };

_Static_assert(sizeof(float) == 4U, "VecCore .vbin requires 32-bit float");
_Static_assert(sizeof(uint32_t) == 4U, "VecCore .vbin requires 32-bit uint32_t");
_Static_assert(sizeof(uint64_t) == 8U, "VecCore .vbin requires 64-bit uint64_t");
_Static_assert(VEC_IO_CHUNK_BYTES % 8U == 0U, "I/O chunk must hold whole uint64 values");

struct VecStore {
    float*    data;     /* Contiguous flat buffer: capacity * dim floats */
    uint64_t* masks;    /* Contiguous bitmask array: capacity entries */
    float*    norms;    /* Cached L2 norm of each stored vector: capacity entries */
    size_t    count;    /* Number of vectors currently stored */
    size_t    capacity; /* Allocated vector capacity */
    size_t    dim;      /* Dimensionality of each vector */
};

/* ---- Similarity & Distance Kernels (8-Lane IEEE-754 Safe SIMD Kernels) ---- */

/*
 * Internal read-only `restrict` kernels accumulate into 8 independent float32
 * lanes. Because each lane preserves strict IEEE-754 summation order without
 * reassociating across lanes, GCC/Clang's SLP vectorizer emits native SIMD
 * (AVX2/SSE/NEON) instructions under `-O3 -march=native -fno-math-errno`
 * without requiring `-ffast-math` (keeping NaN/Inf/isfinite() intact).
 * Passing the same pointer as `a` and `b` is fine: neither is written through.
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

/* L2 norm computed exactly the same way everywhere, so cached norms match on-the-fly ones. */
static float l2_norm(const float* v, size_t dim) {
    return sqrtf(dot_kernel(v, v, dim));
}

/* Shared cosine arithmetic for vec_cosine_similarity() and the search kernel. */
static float cosine_from_parts(float dot, float norm_a, float norm_b) {
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    float denom = norm_a * norm_b;
    if (denom == 0.0f) {
        return 0.0f; /* product underflowed */
    }
    float sim = dot / denom;
    if (sim > 1.0f) {
        sim = 1.0f;
    } else if (sim < -1.0f) {
        sim = -1.0f;
    }
    return sim; /* NaN (inf/inf on overflowing inputs) passes through and ranks last */
}

static bool all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

/* ---- Buffer Management ---- */

/**
 * Safely compute byte sizes for the data, mask and norm buffers, checking for overflow.
 * Returns 0 on success, or -1 if any multiplication would overflow.
 */
static int vec_compute_buffer_sizes(
    size_t  capacity,
    size_t  dim,
    size_t* out_data_bytes,
    size_t* out_mask_bytes,
    size_t* out_norm_bytes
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
    *out_norm_bytes = capacity * sizeof(float); /* <= mask bytes, cannot overflow */
    return 0;
}

/**
 * Ensure capacity for at least `needed` vectors, doubling (or jumping straight to
 * `needed` for large batches). Each realloc result is committed immediately so the old
 * buffers are never leaked or left dangling; `capacity` is only raised once all three
 * buffers have grown, so a failed grow leaves the store valid and unchanged.
 */
static int vec_reserve(VecStore* store, size_t needed) {
    if (needed <= store->capacity) {
        return 0;
    }
    if (needed > VECCORE_MAX_COUNT) {
        return -1;
    }

    size_t new_capacity = (store->capacity == 0) ? VEC_DEFAULT_CAPACITY : store->capacity;
    while (new_capacity < needed) {
        if (new_capacity > SIZE_MAX / 2U) {
            new_capacity = needed;
            break;
        }
        new_capacity *= 2U;
    }
    if (new_capacity > VECCORE_MAX_COUNT) {
        new_capacity = VECCORE_MAX_COUNT;
    }

    size_t new_data_bytes = 0;
    size_t new_mask_bytes = 0;
    size_t new_norm_bytes = 0;
    if (vec_compute_buffer_sizes(new_capacity, store->dim, &new_data_bytes, &new_mask_bytes,
                                 &new_norm_bytes) != 0) {
        return -1;
    }

    float* new_data = (float*)realloc(store->data, new_data_bytes);
    if (new_data == NULL) {
        return -1;
    }
    store->data = new_data;

    uint64_t* new_masks = (uint64_t*)realloc(store->masks, new_mask_bytes);
    if (new_masks == NULL) {
        return -1;
    }
    store->masks = new_masks;

    float* new_norms = (float*)realloc(store->norms, new_norm_bytes);
    if (new_norms == NULL) {
        return -1;
    }
    store->norms    = new_norms;
    store->capacity = new_capacity;
    return 0;
}

VecStore* vec_create(size_t capacity, size_t dim) {
    if (dim == 0) {
        return NULL;
    }

    size_t initial_capacity = (capacity == 0) ? VEC_DEFAULT_CAPACITY : capacity;
    if (initial_capacity > VECCORE_MAX_COUNT) {
        if (capacity != 0) {
            return NULL;
        }
        initial_capacity = VECCORE_MAX_COUNT; /* tiny test-only limits */
    }

    size_t data_bytes = 0;
    size_t mask_bytes = 0;
    size_t norm_bytes = 0;
    if (vec_compute_buffer_sizes(initial_capacity, dim, &data_bytes, &mask_bytes,
                                 &norm_bytes) != 0) {
        return NULL;
    }

    VecStore* store = (VecStore*)malloc(sizeof(VecStore));
    if (store == NULL) {
        return NULL;
    }

    store->data  = (float*)malloc(data_bytes);
    store->masks = (uint64_t*)malloc(mask_bytes);
    store->norms = (float*)malloc(norm_bytes);
    if (store->data == NULL || store->masks == NULL || store->norms == NULL) {
        free(store->data);
        free(store->masks);
        free(store->norms);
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
    free(store->norms);
    free(store);
}

int vec_add_batch(VecStore* store, const float* vectors, const uint64_t* bitmasks, size_t n) {
    if (store == NULL) {
        return -1;
    }
    if (n == 0) {
        return 0;
    }
    if (vectors == NULL) {
        return -1;
    }
    if (n > VECCORE_MAX_COUNT - store->count) {
        return -1;
    }

    const size_t dim = store->dim;
    if (n > SIZE_MAX / dim) {
        return -1;
    }
    /* Validate everything before mutating anything: the batch is all-or-nothing. */
    if (!all_finite(vectors, n * dim)) {
        return -1;
    }
    if (vec_reserve(store, store->count + n) != 0) {
        return -1;
    }

    memcpy(&store->data[store->count * dim], vectors, n * dim * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        size_t slot        = store->count + i;
        store->masks[slot] = (bitmasks != NULL) ? bitmasks[i] : 0ULL;
        store->norms[slot] = l2_norm(&store->data[slot * dim], dim);
    }
    store->count += n;
    return 0;
}

int vec_add(VecStore* store, const float* vector, uint64_t bitmask) {
    if (store == NULL || vector == NULL) {
        return -1;
    }
    return vec_add_batch(store, vector, &bitmask, 1U);
}

int vec_update(VecStore* store, size_t index, const float* vector, uint64_t bitmask) {
    if (store == NULL || vector == NULL || index >= store->count) {
        return -1;
    }
    if (!all_finite(vector, store->dim)) {
        return -1;
    }
    float* slot = &store->data[index * store->dim];
    memmove(slot, vector, store->dim * sizeof(float)); /* memmove: `vector` may alias slot */
    store->masks[index] = bitmask;
    store->norms[index] = l2_norm(slot, store->dim);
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

/*
 * On little-endian hosts the in-memory float/uint64 arrays already have the on-disk
 * byte order, so they are written/read with a single fwrite/fread. Elsewhere (or when
 * built with -DVECCORE_FORCE_PORTABLE_IO, which the test suite uses to exercise this
 * path on x86) every element is converted explicitly.
 */
static bool use_native_io(void) {
#ifdef VECCORE_FORCE_PORTABLE_IO
    return false;
#else
    const uint16_t probe = 1U;
    uint8_t        first = 0U;
    memcpy(&first, &probe, 1U);
    return first == 1U;
#endif
}

static int write_floats_le(FILE* fp, const float* src, size_t n) {
    if (use_native_io()) {
        return (fwrite(src, sizeof(float), n, fp) == n) ? 0 : -1;
    }
    uint8_t buf[VEC_IO_CHUNK_BYTES];
    size_t  used = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &src[i], sizeof(bits));
        write_u32_le(buf + used, bits);
        used += 4U;
        if (used == sizeof(buf)) {
            if (fwrite(buf, 1U, used, fp) != used) {
                return -1;
            }
            used = 0;
        }
    }
    return (used == 0 || fwrite(buf, 1U, used, fp) == used) ? 0 : -1;
}

static int write_u64s_le(FILE* fp, const uint64_t* src, size_t n) {
    if (use_native_io()) {
        return (fwrite(src, sizeof(uint64_t), n, fp) == n) ? 0 : -1;
    }
    uint8_t buf[VEC_IO_CHUNK_BYTES];
    size_t  used = 0;
    for (size_t i = 0; i < n; i++) {
        write_u64_le(buf + used, src[i]);
        used += 8U;
        if (used == sizeof(buf)) {
            if (fwrite(buf, 1U, used, fp) != used) {
                return -1;
            }
            used = 0;
        }
    }
    return (used == 0 || fwrite(buf, 1U, used, fp) == used) ? 0 : -1;
}

/* Read `n` little-endian floats straight into `dst`, then fix byte order in place. */
static int read_floats_le(FILE* fp, float* dst, size_t n) {
    if (fread(dst, sizeof(float), n, fp) != n) {
        return -1;
    }
    if (!use_native_io()) {
        for (size_t i = 0; i < n; i++) {
            uint8_t raw[4];
            memcpy(raw, &dst[i], sizeof(raw));
            uint32_t bits = read_u32_le(raw);
            memcpy(&dst[i], &bits, sizeof(bits));
        }
    }
    return 0;
}

static int read_u64s_le(FILE* fp, uint64_t* dst, size_t n) {
    if (fread(dst, sizeof(uint64_t), n, fp) != n) {
        return -1;
    }
    if (!use_native_io()) {
        for (size_t i = 0; i < n; i++) {
            uint8_t raw[8];
            memcpy(raw, &dst[i], sizeof(raw));
            dst[i] = read_u64_le(raw);
        }
    }
    return 0;
}

/**
 * Determine the total size of `fp` with 64-bit offsets and seek back to the payload.
 * Returns -1 for non-seekable streams (pipes, FIFOs) instead of skipping validation.
 */
static int file_size_and_rewind_to_payload(FILE* fp, uint64_t* out_size) {
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        return -1;
    }
    long long size = _ftelli64(fp);
    if (size < 0) {
        return -1;
    }
    if (_fseeki64(fp, (long long)VEC_VBIN_HEADER_SIZE, SEEK_SET) != 0) {
        return -1;
    }
#else
    if (fseeko(fp, 0, SEEK_END) != 0) {
        return -1;
    }
    off_t size = ftello(fp);
    if (size < 0) {
        return -1;
    }
    if (fseeko(fp, (off_t)VEC_VBIN_HEADER_SIZE, SEEK_SET) != 0) {
        return -1;
    }
#endif
    *out_size = (uint64_t)size;
    return 0;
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
        if (write_floats_le(fp, store->data, store->count * store->dim) != 0) {
            goto fail;
        }
        if (write_u64s_le(fp, store->masks, store->count) != 0) {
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
    if (count_u64 > (uint64_t)VECCORE_MAX_COUNT) {
        goto fail;
    }

#if SIZE_MAX < UINT64_MAX
    if (dim_u64 > (uint64_t)SIZE_MAX) {
        goto fail;
    }
#endif

    size_t dim        = (size_t)dim_u64;
    size_t count      = (size_t)count_u64;
    size_t data_bytes = 0;
    size_t mask_bytes = 0;
    size_t norm_bytes = 0;

    if (count > 0) {
        if (vec_compute_buffer_sizes(count, dim, &data_bytes, &mask_bytes, &norm_bytes) != 0) {
            goto fail;
        }
    }

    if ((uint64_t)data_bytes > UINT64_MAX - VEC_VBIN_HEADER_SIZE) {
        goto fail;
    }
    uint64_t header_plus_data = (uint64_t)VEC_VBIN_HEADER_SIZE + (uint64_t)data_bytes;
    if ((uint64_t)mask_bytes > UINT64_MAX - header_plus_data) {
        goto fail;
    }
    uint64_t expected_file_bytes = header_plus_data + (uint64_t)mask_bytes;

    /*
     * Validate the exact file size BEFORE allocating heap buffers. This rejects
     * truncated files, trailing garbage, and corrupted headers claiming huge
     * counts/dims without risking a giant allocation. Non-seekable inputs fail here
     * rather than silently skipping the check.
     */
    uint64_t file_size = 0;
    if (file_size_and_rewind_to_payload(fp, &file_size) != 0) {
        goto fail;
    }
    if (file_size != expected_file_bytes) {
        goto fail;
    }

    /* For count == 0, vec_create(0, dim) allocates default capacity for future adds. */
    store = vec_create(count, dim);
    if (store == NULL) {
        goto fail;
    }

    if (count > 0) {
        size_t total_floats = count * dim;
        if (read_floats_le(fp, store->data, total_floats) != 0) {
            goto fail;
        }
        if (!all_finite(store->data, total_floats)) {
            goto fail;
        }
        if (read_u64s_le(fp, store->masks, count) != 0) {
            goto fail;
        }
        for (size_t i = 0; i < count; i++) {
            store->norms[i] = l2_norm(&store->data[i * dim], dim);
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

/* ---- Public Kernels ---- */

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
    return cosine_from_parts(dot_kernel(a, b, dim), l2_norm(a, dim), l2_norm(b, dim));
}

float vec_euclidean_distance(const float* a, const float* b, size_t dim) {
    if (a == NULL || b == NULL || dim == 0) {
        return 0.0f;
    }
    return sqrtf(l2_sq_kernel(a, b, dim));
}

/* ---- Search Kernels ---- */

/* Single pass: the candidate's norm is cached at insert/load time. */
static inline float cosine_search_kernel(
    const float* restrict query,
    const float* restrict candidate,
    size_t                dim,
    float                 query_norm,
    float                 candidate_norm
) {
    if (query_norm == 0.0f || candidate_norm == 0.0f) {
        return 0.0f;
    }
    return cosine_from_parts(dot_kernel(query, candidate, dim), query_norm, candidate_norm);
}

/* ---- Top-K In-Place Bounded Heap Helpers ---- */

/**
 * Return true if candidate `a` outranks `b` under the active metric ordering.
 * This is a strict total order: every NaN score ranks below every number (for all
 * metrics), equal scores (and NaN vs NaN) are broken by ascending vector ID.
 * Without the NaN branch, NaN compares "not better and not worse" than everything,
 * which corrupts the heap and lets a NaN hit stick at rank #1.
 */
static inline bool result_is_better(SearchResult a, SearchResult b, bool higher_is_better) {
    /* Fast path: two ordinary comparisons decide almost every call. */
    if (higher_is_better) {
        if (a.score > b.score) {
            return true;
        }
        if (a.score < b.score) {
            return false;
        }
    } else {
        if (a.score < b.score) {
            return true;
        }
        if (a.score > b.score) {
            return false;
        }
    }
    /* Reached only for equal scores or when a NaN is involved (all comparisons false). */
    const bool a_nan = isnan(a.score);
    const bool b_nan = isnan(b.score);
    if (a_nan != b_nan) {
        return b_nan;
    }
    return a.id < b.id;
}

/**
 * Restore the bounded heap invariant moving upward so that the WORST candidate
 * in the current Top-K sits at index 0.
 */
static inline void heap_sift_up(SearchResult* heap, size_t idx, bool higher_is_better) {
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
static inline void heap_sift_down(SearchResult* heap, size_t size, size_t idx, bool higher_is_better) {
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

size_t vec_search_range(
    const VecStore* store,
    const float*    query,
    uint64_t        required_mask,
    uint64_t        excluded_mask,
    MetricType      metric,
    size_t          begin,
    size_t          end,
    size_t          top_k,
    SearchResult*   out_results
) {
    if (store == NULL || query == NULL || out_results == NULL || top_k == 0 || store->count == 0) {
        return 0;
    }
    if (begin >= end || end > store->count) {
        return 0;
    }

    /* No item can simultaneously possess and lack the same bit. */
    if ((required_mask & excluded_mask) != 0ULL) {
        return 0;
    }

    const size_t dim = store->dim;
    if (!all_finite(query, dim)) {
        return 0;
    }

    bool  higher_is_better = (metric != METRIC_EUCLIDEAN);
    float query_norm       = 0.0f;
    if (metric == METRIC_COSINE) {
        query_norm = l2_norm(query, dim);
    } else if (metric != METRIC_EUCLIDEAN && metric != METRIC_DOT) {
        return 0;
    }

    /* Hoist invariant struct fields into locals to prevent aliasing reloads per iteration. */
    const float* restrict    data  = store->data;
    const uint64_t* restrict masks = store->masks;
    const float* restrict    norms = store->norms;
    size_t                   found = 0;

    /*
     * One specialized loop per metric: the kernel is inlined straight into the scan
     * instead of being called through a function pointer for every candidate.
     * Squared L2 is compared during the scan; sqrtf() is applied to the final Top-K only.
     */
#define VEC_SCAN_LOOP(SCORE_EXPR, HIB)                                                  \
    for (size_t i = begin; i < end; i++) {                                              \
        /* 64-bit bitwise pre-filter before any floating-point work. */                 \
        const uint64_t item_mask = masks[i];                                            \
        if ((item_mask & required_mask) != required_mask) {                             \
            continue;                                                                   \
        }                                                                               \
        if ((item_mask & excluded_mask) != 0ULL) {                                      \
            continue;                                                                   \
        }                                                                               \
        const float* candidate = &data[i * dim];                                        \
        SearchResult cand_result = {                                                    \
            .id    = (uint32_t)i, /* i < count <= VECCORE_MAX_COUNT <= UINT32_MAX */    \
            .score = (SCORE_EXPR)                                                       \
        };                                                                              \
        if (found < top_k) {                                                            \
            out_results[found] = cand_result;                                           \
            heap_sift_up(out_results, found, (HIB));                                    \
            found++;                                                                    \
        } else if (result_is_better(cand_result, out_results[0], (HIB))) {              \
            out_results[0] = cand_result;                                               \
            heap_sift_down(out_results, found, 0, (HIB));                               \
        }                                                                               \
    }

    switch (metric) {
        case METRIC_COSINE:
            VEC_SCAN_LOOP(cosine_search_kernel(query, candidate, dim, query_norm, norms[i]), true)
            break;
        case METRIC_EUCLIDEAN:
            VEC_SCAN_LOOP(l2_sq_kernel(query, candidate, dim), false)
            break;
        case METRIC_DOT:
            VEC_SCAN_LOOP(dot_kernel(query, candidate, dim), true)
            break;
        default:
            return 0;
    }
#undef VEC_SCAN_LOOP

    /*
     * In-place heapsort: repeatedly move the current worst element from out_results[0]
     * to the tail out_results[end], leaving out_results[0 .. found-1] sorted in
     * descending relevance order (best match at index 0).
     */
    if (found > 1) {
        for (size_t last = found - 1; last > 0; last--) {
            SearchResult tmp  = out_results[0];
            out_results[0]    = out_results[last];
            out_results[last] = tmp;
            heap_sift_down(out_results, last, 0, higher_is_better);
        }
    }

    if (metric == METRIC_EUCLIDEAN) {
        for (size_t i = 0; i < found; i++) {
            out_results[i].score = sqrtf(out_results[i].score);
        }
    }

    return found;
}

size_t vec_search(
    const VecStore* store,
    const float*    query,
    uint64_t        required_mask,
    uint64_t        excluded_mask,
    MetricType      metric,
    size_t          top_k,
    SearchResult*   out_results
) {
    if (store == NULL) {
        return 0;
    }
    return vec_search_range(store, query, required_mask, excluded_mask, metric, 0,
                            store->count, top_k, out_results);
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
