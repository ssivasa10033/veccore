#include "veccore.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static void test_create_and_destroy(void) {
    /* Invalid zero dimensionality must fail cleanly */
    assert(vec_create(4, 0) == NULL);

    /* Overflowing capacity * dim or byte-size calculations must fail cleanly */
    assert(vec_create(SIZE_MAX, 4) == NULL);
    assert(vec_create(4, SIZE_MAX) == NULL);
    assert(vec_create((SIZE_MAX / sizeof(float)) + 1U, 1) == NULL);

    /* Zero capacity should fall back to a valid default capacity */
    VecStore* default_store = vec_create(0, 3);
    assert(default_store != NULL);
    assert(vec_count(default_store) == 0);
    assert(vec_capacity(default_store) >= 1);
    assert(vec_dim(default_store) == 3);
    vec_destroy(default_store);

    /* Standard creation */
    VecStore* store = vec_create(4, 3);
    assert(store != NULL);
    assert(vec_count(store) == 0);
    assert(vec_capacity(store) == 4);
    assert(vec_dim(store) == 3);
    vec_destroy(store);

    /* NULL destroy must be a safe no-op */
    vec_destroy(NULL);
}

static void test_add_and_read(void) {
    VecStore* store = vec_create(4, 3);
    assert(store != NULL);

    const float v0[3] = { 1.0f, -2.5f, 3.25f };
    const float v1[3] = { 0.0f,  0.5f, 9.75f };
    const float v2[3] = { -4.0f, 8.0f, -16.0f };

    const uint64_t m0 = 0ULL;
    const uint64_t m1 = (1ULL << 0) | (1ULL << 5);
    const uint64_t m2 = (1ULL << 63) | 0xDEADBEEFULL;

    /* Invalid arguments */
    assert(vec_add(NULL, v0, m0) == -1);
    assert(vec_add(store, NULL, m0) == -1);
    assert(vec_count(store) == 0);

    /* Valid insertions */
    assert(vec_add(store, v0, m0) == 0);
    assert(vec_add(store, v1, m1) == 0);
    assert(vec_add(store, v2, m2) == 0);
    assert(vec_count(store) == 3);
    assert(vec_capacity(store) == 4);

    /* Verify stored floats and bitmasks */
    const float* out0 = vec_get_vector(store, 0);
    const float* out1 = vec_get_vector(store, 1);
    const float* out2 = vec_get_vector(store, 2);
    assert(out0 != NULL && out1 != NULL && out2 != NULL);

    for (size_t j = 0; j < 3; j++) {
        assert(out0[j] == v0[j]);
        assert(out1[j] == v1[j]);
        assert(out2[j] == v2[j]);
    }

    uint64_t got_mask = 0;
    assert(vec_get_mask(store, 0, &got_mask) == 0 && got_mask == m0);
    assert(vec_get_mask(store, 1, &got_mask) == 0 && got_mask == m1);
    assert(vec_get_mask(store, 2, &got_mask) == 0 && got_mask == m2);

    vec_destroy(store);
}

static void test_realloc_growth(void) {
    const size_t dim         = 4;
    const size_t total_items = 100;

    /* Start tiny (capacity 2) to force multiple doublings: 2->4->8->16->32->64->128 */
    VecStore* store = vec_create(2, dim);
    assert(store != NULL);
    assert(vec_capacity(store) == 2);

    for (size_t i = 0; i < total_items; i++) {
        float vec[4];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i * dim + j) * 0.5f;
        }
        uint64_t mask = (1ULL << (i % 64U)) | (uint64_t)i;
        assert(vec_add(store, vec, mask) == 0);
        assert(vec_count(store) == i + 1);
    }

    assert(vec_count(store) == total_items);
    assert(vec_capacity(store) == 128);

    /* Confirm every entry survived every realloc intact */
    for (size_t i = 0; i < total_items; i++) {
        const float* stored = vec_get_vector(store, i);
        assert(stored != NULL);
        for (size_t j = 0; j < dim; j++) {
            float expected = (float)(i * dim + j) * 0.5f;
            assert(stored[j] == expected);
        }

        uint64_t got_mask      = 0;
        uint64_t expected_mask = (1ULL << (i % 64U)) | (uint64_t)i;
        assert(vec_get_mask(store, i, &got_mask) == 0);
        assert(got_mask == expected_mask);
    }

    vec_destroy(store);
}

static void test_accessor_bounds(void) {
    uint64_t mask = 0;

    assert(vec_count(NULL) == 0);
    assert(vec_capacity(NULL) == 0);
    assert(vec_dim(NULL) == 0);
    assert(vec_get_vector(NULL, 0) == NULL);
    assert(vec_get_mask(NULL, 0, &mask) == -1);

    VecStore* store = vec_create(2, 2);
    assert(store != NULL);

    /* Empty store bounds */
    assert(vec_get_vector(store, 0) == NULL);
    assert(vec_get_mask(store, 0, &mask) == -1);

    const float v[2] = { 3.0f, 4.0f };
    assert(vec_add(store, v, 0x42ULL) == 0);

    /* Out-of-bounds index and NULL out_mask */
    assert(vec_get_vector(store, 1) == NULL);
    assert(vec_get_mask(store, 0, NULL) == -1);
    assert(vec_get_mask(store, 1, &mask) == -1);

    vec_destroy(store);
}

int main(void) {
    test_create_and_destroy();
    test_add_and_read();
    test_realloc_growth();
    test_accessor_bounds();

    printf("All Phase 1 VecCore tests passed!\n");
    return 0;
}
