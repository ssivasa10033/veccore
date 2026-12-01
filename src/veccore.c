#include "veccore.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VEC_DEFAULT_CAPACITY 16U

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
