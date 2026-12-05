#include "veccore.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int approx_equal(float a, float b, float eps) {
    if (isnan(a) || isinf(a) || isnan(b) || isinf(b)) {
        return 0;
    }
    return fabsf(a - b) <= eps;
}

static int float_bits_equal(float a, float b) {
    return memcmp(&a, &b, sizeof(float)) == 0;
}

static void write_raw_bytes(const char* path, const void* data, size_t len) {
    FILE* fp = fopen(path, "wb");
    assert(fp != NULL);
    if (len > 0) {
        assert(fwrite(data, 1U, len, fp) == len);
    }
    assert(fclose(fp) == 0);
}

static long get_file_size(const char* path) {
    FILE* fp = fopen(path, "rb");
    assert(fp != NULL);
    assert(fseek(fp, 0, SEEK_END) == 0);
    long sz = ftell(fp);
    assert(fclose(fp) == 0);
    return sz;
}

static void pack_vbin_header(
    uint8_t     out[24],
    const char  magic[4],
    uint32_t    version,
    uint64_t    dim,
    uint64_t    count
) {
    memcpy(out, magic, 4U);
    out[4] = (uint8_t)(version & 0xFFU);
    out[5] = (uint8_t)((version >> 8U) & 0xFFU);
    out[6] = (uint8_t)((version >> 16U) & 0xFFU);
    out[7] = (uint8_t)((version >> 24U) & 0xFFU);
    for (size_t i = 0; i < 8U; i++) {
        out[8U + i]  = (uint8_t)((dim >> (8U * i)) & 0xFFULL);
        out[16U + i] = (uint8_t)((count >> (8U * i)) & 0xFFULL);
    }
}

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

static void test_math_kernels_exact(void) {
    const float eps = 1e-5f;

    /* Hand-calculated Dot Product */
    const float a3[3] = { 1.0f, 2.0f, 3.0f };
    const float b3[3] = { 4.0f, 5.0f, 6.0f };
    assert(approx_equal(vec_dot_product(a3, b3, 3), 32.0f, eps));

    const float ortho_a[3] = { 1.0f, 0.0f, -1.0f };
    const float ortho_b[3] = { 1.0f, 5.0f,  1.0f };
    assert(approx_equal(vec_dot_product(ortho_a, ortho_b, 3), 0.0f, eps));

    const float neg_a[2] = {  2.0f, -3.0f };
    const float neg_b[2] = { -4.0f,  5.0f };
    assert(approx_equal(vec_dot_product(neg_a, neg_b, 2), -23.0f, eps));

    /* Hand-calculated Cosine Similarity */
    const float scaled[3] = { 2.0f, 4.0f, 6.0f };
    const float opp[3]    = { -2.0f, -4.0f, -6.0f };
    assert(approx_equal(vec_cosine_similarity(a3, scaled, 3), 1.0f, eps));
    assert(approx_equal(vec_cosine_similarity(a3, opp, 3), -1.0f, eps));

    const float unit_x[3] = { 1.0f, 0.0f, 0.0f };
    const float unit_y[3] = { 0.0f, 1.0f, 0.0f };
    assert(approx_equal(vec_cosine_similarity(unit_x, unit_y, 3), 0.0f, eps));

    const float d2_x[2]    = { 1.0f, 0.0f };
    const float d2_diag[2] = { 1.0f, 1.0f };
    assert(approx_equal(vec_cosine_similarity(d2_x, d2_diag, 2), 0.70710678f, eps));

    const float p34[2] = { 3.0f, 4.0f };
    const float p43[2] = { 4.0f, 3.0f };
    assert(approx_equal(vec_cosine_similarity(p34, p43, 2), 0.96f, eps));

    /* Hand-calculated Euclidean (L2) Distance */
    const float same[3] = { 3.0f, -4.0f, 5.0f };
    assert(approx_equal(vec_euclidean_distance(same, same, 3), 0.0f, eps));

    const float e1[2] = { 1.0f, 2.0f };
    const float e2[2] = { 4.0f, 6.0f }; /* dx=3, dy=4 -> L2=5 */
    assert(approx_equal(vec_euclidean_distance(e1, e2, 2), 5.0f, eps));

    const float e3[3] = { 1.0f, 2.0f, 3.0f };
    const float e4[3] = { 3.0f, 5.0f, 9.0f }; /* dx=2, dy=3, dz=6 -> sqrt(49)=7 */
    assert(approx_equal(vec_euclidean_distance(e3, e4, 3), 7.0f, eps));

    /* End-to-end vec_search() verification where all 3 metrics rank differently */
    VecStore* store = vec_create(8, 2);
    assert(store != NULL);

    const float v0[2] = {  6.0f, 8.0f }; /* dot= 6, cos= 0.6, L2=sqrt(89) */
    const float v1[2] = {  1.0f, 0.0f }; /* dot= 1, cos= 1.0, L2=0 */
    const float v2[2] = {  2.0f, 0.0f }; /* dot= 2, cos= 1.0, L2=1 */
    const float v3[2] = { -1.0f, 0.0f }; /* dot=-1, cos=-1.0, L2=2 */
    const float v4[2] = {  3.0f, 4.0f }; /* dot= 3, cos= 0.6, L2=sqrt(20) */
    assert(vec_add(store, v0, 0ULL) == 0);
    assert(vec_add(store, v1, 0ULL) == 0);
    assert(vec_add(store, v2, 0ULL) == 0);
    assert(vec_add(store, v3, 0ULL) == 0);
    assert(vec_add(store, v4, 0ULL) == 0);

    const float query[2] = { 1.0f, 0.0f };
    SearchResult res[5];

    /* METRIC_DOT: 0 (6.0), 4 (3.0), 2 (2.0), 1 (1.0), 3 (-1.0) */
    size_t n = vec_search(store, query, 0ULL, 0ULL, METRIC_DOT, 5, res);
    assert(n == 5);
    assert(res[0].id == 0 && approx_equal(res[0].score,  6.0f, eps));
    assert(res[1].id == 4 && approx_equal(res[1].score,  3.0f, eps));
    assert(res[2].id == 2 && approx_equal(res[2].score,  2.0f, eps));
    assert(res[3].id == 1 && approx_equal(res[3].score,  1.0f, eps));
    assert(res[4].id == 3 && approx_equal(res[4].score, -1.0f, eps));

    /* METRIC_COSINE with tie-breaking by ascending id: 1 (1.0), 2 (1.0), 0 (0.6), 4 (0.6), 3 (-1.0) */
    n = vec_search(store, query, 0ULL, 0ULL, METRIC_COSINE, 5, res);
    assert(n == 5);
    assert(res[0].id == 1 && approx_equal(res[0].score,  1.0f, eps));
    assert(res[1].id == 2 && approx_equal(res[1].score,  1.0f, eps));
    assert(res[2].id == 0 && approx_equal(res[2].score,  0.6f, eps));
    assert(res[3].id == 4 && approx_equal(res[3].score,  0.6f, eps));
    assert(res[4].id == 3 && approx_equal(res[4].score, -1.0f, eps));

    /* METRIC_EUCLIDEAN ascending non-negative L2: 1 (0), 2 (1), 3 (2), 4 (sqrt(20)), 0 (sqrt(89)) */
    n = vec_search(store, query, 0ULL, 0ULL, METRIC_EUCLIDEAN, 5, res);
    assert(n == 5);
    assert(res[0].id == 1 && approx_equal(res[0].score, 0.0f, eps));
    assert(res[1].id == 2 && approx_equal(res[1].score, 1.0f, eps));
    assert(res[2].id == 3 && approx_equal(res[2].score, 2.0f, eps));
    assert(res[3].id == 4 && approx_equal(res[3].score, sqrtf(20.0f), eps));
    assert(res[4].id == 0 && approx_equal(res[4].score, sqrtf(89.0f), eps));

    vec_destroy(store);
}

static void test_zero_vector_edge_cases(void) {
    const float eps     = 1e-5f;
    const float zero[3] = { 0.0f, 0.0f, 0.0f };
    const float pos[3]  = { 3.0f, 4.0f, 0.0f };
    const float neg[3]  = { -3.0f, -4.0f, 0.0f };

    /* Direct kernel calls must never produce NaN or divide-by-zero */
    float c1 = vec_cosine_similarity(zero, pos, 3);
    float c2 = vec_cosine_similarity(pos, zero, 3);
    float c3 = vec_cosine_similarity(zero, zero, 3);
    assert(!isnan(c1) && c1 == 0.0f);
    assert(!isnan(c2) && c2 == 0.0f);
    assert(!isnan(c3) && c3 == 0.0f);

    assert(approx_equal(vec_dot_product(zero, pos, 3), 0.0f, eps));
    assert(approx_equal(vec_dot_product(zero, zero, 3), 0.0f, eps));
    assert(approx_equal(vec_euclidean_distance(zero, zero, 3), 0.0f, eps));
    assert(approx_equal(vec_euclidean_distance(zero, pos, 3), 5.0f, eps));

    VecStore* store = vec_create(4, 3);
    assert(store != NULL);
    assert(vec_add(store, neg,  0ULL) == 0); /* id 0 */
    assert(vec_add(store, zero, 0ULL) == 0); /* id 1 */
    assert(vec_add(store, pos,  0ULL) == 0); /* id 2 */

    SearchResult res[3];

    /* Non-zero query against store containing zero vector: pos (1.0), zero (0.0), neg (-1.0) */
    size_t n = vec_search(store, pos, 0ULL, 0ULL, METRIC_COSINE, 3, res);
    assert(n == 3);
    assert(res[0].id == 2 && approx_equal(res[0].score,  1.0f, eps));
    assert(res[1].id == 1 && approx_equal(res[1].score,  0.0f, eps));
    assert(res[2].id == 0 && approx_equal(res[2].score, -1.0f, eps));

    /* Zero query against all 3 metrics */
    n = vec_search(store, zero, 0ULL, 0ULL, METRIC_COSINE, 3, res);
    assert(n == 3);
    for (size_t i = 0; i < n; i++) {
        assert(res[i].id == (uint32_t)i);
        assert(!isnan(res[i].score) && res[i].score == 0.0f);
    }

    n = vec_search(store, zero, 0ULL, 0ULL, METRIC_DOT, 3, res);
    assert(n == 3);
    for (size_t i = 0; i < n; i++) {
        assert(res[i].id == (uint32_t)i);
        assert(!isnan(res[i].score) && res[i].score == 0.0f);
    }

    /* Euclidean distance from zero: zero vector (id 1) is distance 0, neg/pos are distance 5 (id 0 before id 2) */
    n = vec_search(store, zero, 0ULL, 0ULL, METRIC_EUCLIDEAN, 3, res);
    assert(n == 3);
    assert(res[0].id == 1 && approx_equal(res[0].score, 0.0f, eps));
    assert(res[1].id == 0 && approx_equal(res[1].score, 5.0f, eps));
    assert(res[2].id == 2 && approx_equal(res[2].score, 5.0f, eps));

    vec_destroy(store);
}

static void test_bitmask_filtering(void) {
    const uint64_t BIT_SPICY  = (1ULL << 0);
    const uint64_t BIT_SOUR   = (1ULL << 1);
    const uint64_t BIT_SWEET  = (1ULL << 2);
    const uint64_t BIT_UMAMI  = (1ULL << 31);
    const uint64_t BIT_HIGH63 = (1ULL << 63);

    VecStore* store = vec_create(8, 2);
    assert(store != NULL);

    /* Give distinct dot products with query [1, 0] to verify ranking among filtered subsets */
    const float v0[2] = { 10.0f, 0.0f }; /* SPICY | SWEET */
    const float v1[2] = { 20.0f, 0.0f }; /* SPICY | SOUR */
    const float v2[2] = { 30.0f, 0.0f }; /* SPICY | SOUR | HIGH63 */
    const float v3[2] = { 40.0f, 0.0f }; /* SOUR | UMAMI */
    const float v4[2] = { 50.0f, 0.0f }; /* 0ULL (no tags) */

    assert(vec_add(store, v0, BIT_SPICY | BIT_SWEET) == 0);
    assert(vec_add(store, v1, BIT_SPICY | BIT_SOUR) == 0);
    assert(vec_add(store, v2, BIT_SPICY | BIT_SOUR | BIT_HIGH63) == 0);
    assert(vec_add(store, v3, BIT_SOUR | BIT_UMAMI) == 0);
    assert(vec_add(store, v4, 0ULL) == 0);

    const float query[2] = { 1.0f, 0.0f };
    SearchResult res[5];

    /* Matches all (req=0, excl=0) */
    size_t n = vec_search(store, query, 0ULL, 0ULL, METRIC_DOT, 5, res);
    assert(n == 5);
    assert(res[0].id == 4 && res[1].id == 3 && res[2].id == 2 && res[3].id == 1 && res[4].id == 0);

    /* Matches subset: required = SPICY | SOUR -> ids 2, 1 */
    n = vec_search(store, query, BIT_SPICY | BIT_SOUR, 0ULL, METRIC_DOT, 5, res);
    assert(n == 2);
    assert(res[0].id == 2 && res[1].id == 1);

    /* Matches subset on high bit 63 -> only id 2 */
    n = vec_search(store, query, BIT_HIGH63, 0ULL, METRIC_DOT, 5, res);
    assert(n == 1);
    assert(res[0].id == 2);

    /* Matches none: no item has SPICY | UMAMI */
    n = vec_search(store, query, BIT_SPICY | BIT_UMAMI, 0ULL, METRIC_DOT, 5, res);
    assert(n == 0);

    /* Excluded mask alone: exclude SOUR | SWEET -> only id 4 (0ULL) */
    n = vec_search(store, query, 0ULL, BIT_SOUR | BIT_SWEET, METRIC_DOT, 5, res);
    assert(n == 1);
    assert(res[0].id == 4);

    /* Combined required + excluded: require SPICY, exclude HIGH63 | SWEET -> only id 1 */
    n = vec_search(store, query, BIT_SPICY, BIT_HIGH63 | BIT_SWEET, METRIC_DOT, 5, res);
    assert(n == 1);
    assert(res[0].id == 1);

    /* Contradictory masks: bit present in both required and excluded -> 0 */
    n = vec_search(store, query, BIT_SPICY | BIT_SOUR, BIT_SOUR, METRIC_DOT, 5, res);
    assert(n == 0);

    vec_destroy(store);
}

static void test_search_boundary_cases(void) {
    const float eps      = 1e-5f;
    const float query[2] = { 1.0f, 0.0f };
    SearchResult res[10];

    /* Direct kernel NULL / dim == 0 guards */
    assert(vec_dot_product(NULL, query, 2) == 0.0f);
    assert(vec_dot_product(query, NULL, 2) == 0.0f);
    assert(vec_dot_product(query, query, 0) == 0.0f);
    assert(vec_cosine_similarity(NULL, query, 2) == 0.0f);
    assert(vec_cosine_similarity(query, NULL, 2) == 0.0f);
    assert(vec_cosine_similarity(query, query, 0) == 0.0f);
    assert(vec_euclidean_distance(NULL, query, 2) == 0.0f);
    assert(vec_euclidean_distance(query, NULL, 2) == 0.0f);
    assert(vec_euclidean_distance(query, query, 0) == 0.0f);

    /* NULL store */
    assert(vec_search(NULL, query, 0ULL, 0ULL, METRIC_COSINE, 5, res) == 0);

    /* Empty store */
    VecStore* empty = vec_create(4, 2);
    assert(empty != NULL);
    assert(vec_search(empty, query, 0ULL, 0ULL, METRIC_COSINE, 5, res) == 0);
    assert(vec_search(empty, query, 0ULL, 0ULL, METRIC_DOT, 5, res) == 0);
    assert(vec_search(empty, query, 0ULL, 0ULL, METRIC_EUCLIDEAN, 5, res) == 0);
    vec_destroy(empty);

    /* Small store for NULL / top_k == 0 / top_k > count / invalid metric */
    VecStore* small = vec_create(4, 2);
    assert(small != NULL);
    const float s0[2] = { 2.0f, 0.0f };
    const float s1[2] = { 5.0f, 0.0f };
    const float s2[2] = { 1.0f, 0.0f };
    assert(vec_add(small, s0, 0ULL) == 0);
    assert(vec_add(small, s1, 0ULL) == 0);
    assert(vec_add(small, s2, 0ULL) == 0);

    /* NULL query and NULL out_results */
    assert(vec_search(small, NULL, 0ULL, 0ULL, METRIC_DOT, 3, res) == 0);
    assert(vec_search(small, query, 0ULL, 0ULL, METRIC_DOT, 3, NULL) == 0);

    /* Invalid metric enum */
    assert(vec_search(small, query, 0ULL, 0ULL, (MetricType)99, 3, res) == 0);

    /* top_k == 0 must return 0 and leave out_results untouched */
    res[0].id    = 0xDEADBEEFU;
    res[0].score = -999.0f;
    assert(vec_search(small, query, 0ULL, 0ULL, METRIC_DOT, 0, res) == 0);
    assert(res[0].id == 0xDEADBEEFU && res[0].score == -999.0f);

    /* top_k > count returns count sorted results */
    size_t n = vec_search(small, query, 0ULL, 0ULL, METRIC_DOT, 10, res);
    assert(n == 3);
    assert(res[0].id == 1 && approx_equal(res[0].score, 5.0f, eps));
    assert(res[1].id == 0 && approx_equal(res[1].score, 2.0f, eps));
    assert(res[2].id == 2 && approx_equal(res[2].score, 1.0f, eps));

    /* top_k == 1 returns the single best element */
    n = vec_search(small, query, 0ULL, 0ULL, METRIC_DOT, 1, res);
    assert(n == 1);
    assert(res[0].id == 1 && approx_equal(res[0].score, 5.0f, eps));

    vec_destroy(small);

    /*
     * Bounded Top-K heap stress test: 50 vectors inserted in scrambled rank order.
     * Since gcd(17, 50) == 1, rank = (i * 17) % 50 visits every rank 0..49 once.
     */
    const size_t total = 50;
    VecStore* heap_store = vec_create(total, 2);
    assert(heap_store != NULL);

    uint32_t id_for_rank[50];
    for (size_t i = 0; i < total; i++) {
        size_t rank = (i * 17U) % total;
        id_for_rank[rank] = (uint32_t)i;
        float vec[2] = { (float)(rank + 1U), 1.0f };
        assert(vec_add(heap_store, vec, 0ULL) == 0);
    }

    /* Top-5 Dot Product: highest ranks 49, 48, 47, 46, 45 */
    n = vec_search(heap_store, query, 0ULL, 0ULL, METRIC_DOT, 5, res);
    assert(n == 5);
    for (size_t k = 0; k < 5; k++) {
        size_t expected_rank = 49U - k;
        assert(res[k].id == id_for_rank[expected_rank]);
        assert(approx_equal(res[k].score, (float)(expected_rank + 1U), eps));
    }

    /* Top-5 Cosine Similarity: highest ranks 49, 48, 47, 46, 45 */
    n = vec_search(heap_store, query, 0ULL, 0ULL, METRIC_COSINE, 5, res);
    assert(n == 5);
    for (size_t k = 0; k < 5; k++) {
        size_t expected_rank = 49U - k;
        float  x             = (float)(expected_rank + 1U);
        float  expected_cos  = x / sqrtf(x * x + 1.0f);
        assert(res[k].id == id_for_rank[expected_rank]);
        assert(approx_equal(res[k].score, expected_cos, eps));
    }

    /* Top-5 Euclidean Distance: closest ranks 0, 1, 2, 3, 4 */
    n = vec_search(heap_store, query, 0ULL, 0ULL, METRIC_EUCLIDEAN, 5, res);
    assert(n == 5);
    for (size_t k = 0; k < 5; k++) {
        size_t expected_rank = k;
        float  dx            = (float)expected_rank;
        float  expected_dist = sqrtf(dx * dx + 1.0f);
        assert(res[k].id == id_for_rank[expected_rank]);
        assert(approx_equal(res[k].score, expected_dist, eps));
    }

    vec_destroy(heap_store);
}

static void test_vbin_round_trip(void) {
    const char*  path  = "build/test_vbin_round_trip.vbin";
    const size_t dim   = 5;
    const size_t count = 20;

    /* Start with small capacity to exercise realloc growth before saving. */
    VecStore* orig = vec_create(4, dim);
    assert(orig != NULL);

    /* Include tricky IEEE-754 bit patterns: -0.0f, +0.0f, subnormals, negatives, fractions. */
    const float special0[5] = { -0.0f, +0.0f, FLT_TRUE_MIN, -FLT_TRUE_MIN, 1.0f };
    const float special1[5] = { 3.1415927f, -2.7182818f, 0.12345679f, -999.875f, 42.5f };
    assert(vec_add(orig, special0, 0ULL) == 0);
    assert(vec_add(orig, special1, UINT64_MAX) == 0);

    for (size_t i = 2; i < count; i++) {
        float v[5];
        for (size_t j = 0; j < dim; j++) {
            v[j] = (float)((int)i - 9) * 0.375f + (float)(j + 1U) * ((i % 2U == 0U) ? 1.125f : -0.625f);
        }
        uint64_t mask = ((i % 2U == 0U) ? (1ULL << 0) : 0ULL)
                      | ((i % 3U == 0U) ? (1ULL << 5) : 0ULL)
                      | ((i % 5U == 0U) ? (1ULL << 63) : 0ULL)
                      | ((uint64_t)i << 16U);
        assert(vec_add(orig, v, mask) == 0);
    }

    assert(vec_count(orig) == count);
    assert(vec_save(orig, path) == 0);

    /* Verify exact compact file size: 24B header + count*dim*4B floats + count*8B masks. */
    const long expected_size = (long)(24U + count * dim * sizeof(float) + count * sizeof(uint64_t));
    assert(get_file_size(path) == expected_size);

    VecStore* loaded = vec_load(path);
    assert(loaded != NULL);
    assert(vec_dim(loaded) == dim);
    assert(vec_count(loaded) == count);
    assert(vec_capacity(loaded) >= count);

    /* Exact float bit-equality (including -0.0f sign bit) and exact 64-bit mask equality. */
    for (size_t i = 0; i < count; i++) {
        const float* orig_vec   = vec_get_vector(orig, i);
        const float* loaded_vec = vec_get_vector(loaded, i);
        assert(orig_vec != NULL && loaded_vec != NULL);
        for (size_t j = 0; j < dim; j++) {
            assert(float_bits_equal(orig_vec[j], loaded_vec[j]));
        }

        uint64_t orig_mask   = 0;
        uint64_t loaded_mask = 0;
        assert(vec_get_mask(orig, i, &orig_mask) == 0);
        assert(vec_get_mask(loaded, i, &loaded_mask) == 0);
        assert(orig_mask == loaded_mask);
    }

    /* Identical vec_search results across all 3 metrics, both unfiltered and bitmask-filtered. */
    const float      query[5]   = { 1.5f, -0.75f, 2.25f, -1.0f, 0.5f };
    const MetricType metrics[3] = { METRIC_COSINE, METRIC_EUCLIDEAN, METRIC_DOT };
    const uint64_t   req_cases[2]  = { 0ULL, (1ULL << 0) };
    const uint64_t   excl_cases[2] = { 0ULL, (1ULL << 63) };

    for (size_t m = 0; m < 3; m++) {
        for (size_t f = 0; f < 2; f++) {
            SearchResult res_orig[10];
            SearchResult res_loaded[10];
            size_t n_orig   = vec_search(orig, query, req_cases[f], excl_cases[f], metrics[m], 10, res_orig);
            size_t n_loaded = vec_search(loaded, query, req_cases[f], excl_cases[f], metrics[m], 10, res_loaded);
            assert(n_orig == n_loaded);
            assert(n_orig > 0);
            for (size_t k = 0; k < n_orig; k++) {
                assert(res_orig[k].id == res_loaded[k].id);
                assert(float_bits_equal(res_orig[k].score, res_loaded[k].score));
            }
        }
    }

    /* Reloaded store must remain mutable and safely grow via realloc on subsequent vec_add(). */
    const float    extra_vec[5] = { 9.0f, 8.0f, 7.0f, 6.0f, 5.0f };
    const uint64_t extra_mask   = 0xCAFEBABE12345678ULL;
    assert(vec_add(loaded, extra_vec, extra_mask) == 0);
    assert(vec_count(loaded) == count + 1U);
    const float* appended = vec_get_vector(loaded, count);
    assert(appended != NULL);
    for (size_t j = 0; j < dim; j++) {
        assert(float_bits_equal(appended[j], extra_vec[j]));
    }
    uint64_t appended_mask = 0;
    assert(vec_get_mask(loaded, count, &appended_mask) == 0 && appended_mask == extra_mask);

    vec_destroy(loaded);
    vec_destroy(orig);
    assert(remove(path) == 0);
}

static void test_vbin_empty_store(void) {
    const char*  path = "build/test_vbin_empty.vbin";
    const size_t dim  = 7;

    VecStore* orig = vec_create(8, dim);
    assert(orig != NULL);
    assert(vec_count(orig) == 0);

    assert(vec_save(orig, path) == 0);
    assert(get_file_size(path) == 24L);

    VecStore* loaded = vec_load(path);
    assert(loaded != NULL);
    assert(vec_count(loaded) == 0);
    assert(vec_dim(loaded) == dim);
    assert(vec_capacity(loaded) >= 1);
    assert(vec_get_vector(loaded, 0) == NULL);

    uint64_t mask = 0;
    assert(vec_get_mask(loaded, 0, &mask) == -1);

    const float  query[7] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f };
    SearchResult res[4];
    assert(vec_search(loaded, query, 0ULL, 0ULL, METRIC_COSINE, 4, res) == 0);

    /* Ensure the reloaded empty store accepts new vectors cleanly. */
    assert(vec_add(loaded, query, 0xA5A5ULL) == 0);
    assert(vec_count(loaded) == 1);
    assert(vec_get_mask(loaded, 0, &mask) == 0 && mask == 0xA5A5ULL);
    const float* got = vec_get_vector(loaded, 0);
    assert(got != NULL);
    for (size_t j = 0; j < dim; j++) {
        assert(float_bits_equal(got[j], query[j]));
    }

    vec_destroy(loaded);
    vec_destroy(orig);
    assert(remove(path) == 0);
}

static void test_vbin_errors_and_corruption(void) {
    const char* tmp_path = "build/test_vbin_corrupt.vbin";

    /* Build a small valid store for NULL/invalid-path tests and to synthesize a valid image. */
    VecStore* valid = vec_create(4, 4);
    assert(valid != NULL);
    const float v0[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float v1[4] = { -1.5f, 0.5f, -2.5f, 3.5f };
    const float v2[4] = { 0.0f, -0.0f, 10.0f, -20.0f };
    assert(vec_add(valid, v0, 0x11ULL) == 0);
    assert(vec_add(valid, v1, 0x22ULL) == 0);
    assert(vec_add(valid, v2, (1ULL << 63) | 0x33ULL) == 0);

    /* NULL arguments and nonexistent paths */
    assert(vec_save(NULL, tmp_path) == -1);
    assert(vec_save(valid, NULL) == -1);
    assert(vec_save(NULL, NULL) == -1);
    assert(vec_save(valid, "") == -1);
    assert(vec_save(valid, "build/nonexistent_vbin_dir/out.vbin") == -1);
    assert(vec_load(NULL) == NULL);
    assert(vec_load("build/does_not_exist_veccore.vbin") == NULL);

    /* Save a valid 96-byte fixture (24B header + 48B floats + 24B masks) and read it into RAM. */
    assert(vec_save(valid, tmp_path) == 0);
    assert(get_file_size(tmp_path) == 96L);
    uint8_t good_buf[96];
    FILE*   fp = fopen(tmp_path, "rb");
    assert(fp != NULL);
    assert(fread(good_buf, 1U, sizeof(good_buf), fp) == sizeof(good_buf));
    assert(fclose(fp) == 0);
    assert(remove(tmp_path) == 0);
    vec_destroy(valid);

    /* 1. Empty file (0 bytes) */
    write_raw_bytes(tmp_path, NULL, 0);
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    /* 2. Bad magic bytes */
    uint8_t bad_magic[96];
    memcpy(bad_magic, good_buf, sizeof(good_buf));
    memcpy(bad_magic, "NOPE", 4U);
    write_raw_bytes(tmp_path, bad_magic, sizeof(bad_magic));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    memcpy(bad_magic, good_buf, sizeof(good_buf));
    bad_magic[3] = '\0';
    write_raw_bytes(tmp_path, bad_magic, sizeof(bad_magic));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    /* 3. Unsupported versions (0, 2, UINT32_MAX) */
    const uint32_t bad_versions[3] = { 0U, 2U, UINT32_MAX };
    for (size_t i = 0; i < 3; i++) {
        uint8_t bad_ver[96];
        memcpy(bad_ver, good_buf, sizeof(good_buf));
        pack_vbin_header(bad_ver, "VCOR", bad_versions[i], 4ULL, 3ULL);
        write_raw_bytes(tmp_path, bad_ver, sizeof(bad_ver));
        assert(vec_load(tmp_path) == NULL);
        assert(remove(tmp_path) == 0);
    }

    /* 4. Invalid header metadata: dim == 0, oversized claims, and size_t overflow claims */
    uint8_t bad_hdr[24];
    pack_vbin_header(bad_hdr, "VCOR", 1U, 0ULL, 0ULL);
    write_raw_bytes(tmp_path, bad_hdr, sizeof(bad_hdr));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    pack_vbin_header(bad_hdr, "VCOR", 1U, 1000000ULL, 1000000ULL);
    write_raw_bytes(tmp_path, bad_hdr, sizeof(bad_hdr));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    pack_vbin_header(bad_hdr, "VCOR", 1U, UINT64_MAX, 2ULL);
    write_raw_bytes(tmp_path, bad_hdr, sizeof(bad_hdr));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    /* 5. Truncated mid-header (4, 12, and 23 bytes) */
    const size_t mid_header_lens[3] = { 4U, 12U, 23U };
    for (size_t i = 0; i < 3; i++) {
        write_raw_bytes(tmp_path, good_buf, mid_header_lens[i]);
        assert(vec_load(tmp_path) == NULL);
        assert(remove(tmp_path) == 0);
    }

    /* 6. Truncated mid-vectors (header only = 24B, mid-float = 34B, missing last float = 68B) */
    const size_t mid_vector_lens[3] = { 24U, 34U, 68U };
    for (size_t i = 0; i < 3; i++) {
        write_raw_bytes(tmp_path, good_buf, mid_vector_lens[i]);
        assert(vec_load(tmp_path) == NULL);
        assert(remove(tmp_path) == 0);
    }

    /* 7. Truncated mid-masks (all floats/no masks = 72B, mid-first-mask = 76B, missing 4B = 92B) */
    const size_t mid_mask_lens[3] = { 72U, 76U, 92U };
    for (size_t i = 0; i < 3; i++) {
        write_raw_bytes(tmp_path, good_buf, mid_mask_lens[i]);
        assert(vec_load(tmp_path) == NULL);
        assert(remove(tmp_path) == 0);
    }

    /* 8. Trailing garbage bytes (valid payload + 1 extra byte, and empty header + 1 extra byte) */
    uint8_t trailing_buf[97];
    memcpy(trailing_buf, good_buf, sizeof(good_buf));
    trailing_buf[96] = 0xAAU;
    write_raw_bytes(tmp_path, trailing_buf, sizeof(trailing_buf));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);

    uint8_t empty_trailing[25];
    pack_vbin_header(empty_trailing, "VCOR", 1U, 4ULL, 0ULL);
    empty_trailing[24] = 0x55U;
    write_raw_bytes(tmp_path, empty_trailing, sizeof(empty_trailing));
    assert(vec_load(tmp_path) == NULL);
    assert(remove(tmp_path) == 0);
}

static void test_vec_blend(void) {
    const float eps = 1e-5f;
    float out[4]    = { 0.0f, 0.0f, 0.0f, 0.0f };

    /* NULL and empty-store argument validation */
    assert(vec_blend(NULL, 0, 0, 0.5f, out) == -1);

    VecStore* empty = vec_create(4, 4);
    assert(empty != NULL);
    assert(vec_blend(empty, 0, 0, 0.5f, out) == -1);
    vec_destroy(empty);

    VecStore* store = vec_create(4, 4);
    assert(store != NULL);

    const float a[4]      = { 1.0f, 0.0f, 0.8f, 0.2f }; /* id 0 */
    const float b[4]      = { 0.0f, 1.0f, 0.2f, 0.8f }; /* id 1 */
    const float bridge[4] = { 0.5f, 0.5f, 0.5f, 0.5f }; /* id 2 (exact midpoint) */
    const float far[4]    = { 0.0f, 0.0f, 0.0f, 1.0f }; /* id 3 */

    assert(vec_add(store, a, 1ULL << 0) == 0);
    assert(vec_add(store, b, 1ULL << 0) == 0);
    assert(vec_add(store, bridge, 1ULL << 1) == 0);
    assert(vec_add(store, far, 1ULL << 1) == 0);

    /* NULL out_vector, out-of-bounds IDs, and invalid weights (NaN, +/-Inf, <0, >1) */
    assert(vec_blend(store, 0, 1, 0.5f, NULL) == -1);
    assert(vec_blend(store, 4, 1, 0.5f, out) == -1);
    assert(vec_blend(store, 0, 4, 0.5f, out) == -1);
    assert(vec_blend(store, UINT32_MAX, 0, 0.5f, out) == -1);
    assert(vec_blend(store, 0, 1, -0.0001f, out) == -1);
    assert(vec_blend(store, 0, 1, 1.0001f, out) == -1);
    assert(vec_blend(store, 0, 1, -1.0f, out) == -1);
    assert(vec_blend(store, 0, 1, 2.0f, out) == -1);
    assert(vec_blend(store, 0, 1, (float)NAN, out) == -1);
    assert(vec_blend(store, 0, 1, (float)INFINITY, out) == -1);
    assert(vec_blend(store, 0, 1, -(float)INFINITY, out) == -1);

    /* Exact midpoint (weight_a = 0.5f) */
    assert(vec_blend(store, 0, 1, 0.5f, out) == 0);
    for (size_t j = 0; j < 4; j++) {
        assert(approx_equal(out[j], 0.5f, eps));
    }

    /* Endpoints: weight_a = 1.0f -> a, weight_a = 0.0f -> b */
    assert(vec_blend(store, 0, 1, 1.0f, out) == 0);
    for (size_t j = 0; j < 4; j++) {
        assert(approx_equal(out[j], a[j], eps));
    }
    assert(vec_blend(store, 0, 1, 0.0f, out) == 0);
    for (size_t j = 0; j < 4; j++) {
        assert(approx_equal(out[j], b[j], eps));
    }

    /* Asymmetric weight_a = 0.25f -> 0.25*a + 0.75*b */
    assert(vec_blend(store, 0, 1, 0.25f, out) == 0);
    assert(approx_equal(out[0], 0.25f, eps));
    assert(approx_equal(out[1], 0.75f, eps));
    assert(approx_equal(out[2], 0.35f, eps));
    assert(approx_equal(out[3], 0.65f, eps));

    /* Self-blend preserves vector exactly */
    assert(vec_blend(store, 0, 0, 0.37f, out) == 0);
    for (size_t j = 0; j < 4; j++) {
        assert(approx_equal(out[j], a[j], eps));
    }

    /* End-to-end blend -> filtered search finds the bridge ingredient (bit 1) at rank #1 */
    assert(vec_blend(store, 0, 1, 0.5f, out) == 0);
    SearchResult hits[2];
    size_t n = vec_search(store, out, 1ULL << 1, 0ULL, METRIC_COSINE, 2, hits);
    assert(n == 2);
    assert(hits[0].id == 2 && approx_equal(hits[0].score, 1.0f, eps));
    assert(hits[1].id == 3);

    vec_destroy(store);
}

static void test_simd_tail_dimensions(void) {
    /*
     * Exercise every remainder modulo 8 (1, 3, 5, 7), exact multiples of 8/16/32,
     * off-by-one boundaries (9, 15, 17, 31), and production embedding widths (64, 128, 384)
     * to verify 8-lane SIMD accumulators and deferred L2 sqrtf() match scalar reference math.
     */
    const size_t dims[] = { 1U, 3U, 5U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 64U, 128U, 384U };
    const size_t num_dims = sizeof(dims) / sizeof(dims[0]);
    const float  eps      = 1e-4f;

    float a[384];
    float b[384];
    float c[384];
    float zero[384];
    memset(zero, 0, sizeof(zero));

    for (size_t d_idx = 0; d_idx < num_dims; d_idx++) {
        size_t dim = dims[d_idx];

        /* Deterministic non-trivial positive/negative float32 patterns */
        for (size_t j = 0; j < dim; j++) {
            float sign_a = (j % 3U == 0U) ? -1.0f : 1.0f;
            float sign_b = (j % 2U == 0U) ? 1.0f : -1.0f;
            a[j] = sign_a * (0.125f + (float)((j * 17U + d_idx) % 29U) * 0.0625f);
            b[j] = sign_b * (0.250f + (float)((j * 13U + 5U) % 23U) * 0.0500f);
            c[j] = 0.5f * a[j] + 0.5f * b[j];
        }

        /* Scalar double-precision reference calculations */
        double ref_dot   = 0.0;
        double ref_na_sq = 0.0;
        double ref_nb_sq = 0.0;
        double ref_l2_sq = 0.0;
        for (size_t j = 0; j < dim; j++) {
            double da = (double)a[j];
            double db = (double)b[j];
            double df = da - db;
            ref_dot   += da * db;
            ref_na_sq += da * da;
            ref_nb_sq += db * db;
            ref_l2_sq += df * df;
        }
        float ref_cos = (float)(ref_dot / (sqrt(ref_na_sq) * sqrt(ref_nb_sq)));
        float ref_l2  = (float)sqrt(ref_l2_sq);

        assert(approx_equal(vec_dot_product(a, b, dim), (float)ref_dot, eps));
        assert(approx_equal(vec_cosine_similarity(a, b, dim), ref_cos, eps));
        assert(approx_equal(vec_euclidean_distance(a, b, dim), ref_l2, eps));

        /* Self-aliasing sanity checks (read-only const restrict is safe when a == b) */
        assert(approx_equal(vec_dot_product(a, a, dim), (float)ref_na_sq, eps));
        assert(approx_equal(vec_cosine_similarity(a, a, dim), 1.0f, eps));
        assert(approx_equal(vec_euclidean_distance(a, a, dim), 0.0f, eps));

        /* Verify vec_search() across Cosine (hoisted query_norm), L2 (deferred sqrtf), and Dot */
        VecStore* store = vec_create(4U, dim);
        assert(store != NULL);
        assert(vec_add(store, b, 1ULL << 0) == 0);    /* id 0 */
        assert(vec_add(store, c, 1ULL << 0) == 0);    /* id 1 */
        assert(vec_add(store, a, 1ULL << 0) == 0);    /* id 2 (exact match to query `a`) */
        assert(vec_add(store, zero, 1ULL << 0) == 0); /* id 3 (zero norm) */

        SearchResult hits[4];

        /* Cosine search parity */
        size_t n_cos = vec_search(store, a, 0ULL, 0ULL, METRIC_COSINE, 4U, hits);
        assert(n_cos == 4U);
        assert(hits[0].id == 2U && approx_equal(hits[0].score, 1.0f, eps));
        for (size_t i = 0; i < n_cos; i++) {
            float standalone = vec_cosine_similarity(a, vec_get_vector(store, hits[i].id), dim);
            assert(approx_equal(hits[i].score, standalone, eps));
            if (i + 1U < n_cos) {
                assert(hits[i].score >= hits[i + 1U].score);
            }
        }

        /* Zero-query Cosine search preserves deterministic ascending-ID order with 0.0f scores */
        size_t n_zcos = vec_search(store, zero, 0ULL, 0ULL, METRIC_COSINE, 4U, hits);
        assert(n_zcos == 4U);
        for (size_t i = 0; i < n_zcos; i++) {
            assert(hits[i].id == (uint32_t)i);
            assert(hits[i].score == 0.0f);
        }

        /* Euclidean search parity (verifies deferred sqrtf() matches standalone L2 exactly) */
        size_t n_l2 = vec_search(store, a, 0ULL, 0ULL, METRIC_EUCLIDEAN, 4U, hits);
        assert(n_l2 == 4U);
        assert(hits[0].id == 2U && approx_equal(hits[0].score, 0.0f, eps));
        for (size_t i = 0; i < n_l2; i++) {
            float standalone = vec_euclidean_distance(a, vec_get_vector(store, hits[i].id), dim);
            assert(approx_equal(hits[i].score, standalone, eps));
            if (i + 1U < n_l2) {
                assert(hits[i].score <= hits[i + 1U].score);
            }
        }

        /* Dot search parity */
        size_t n_dot = vec_search(store, a, 0ULL, 0ULL, METRIC_DOT, 4U, hits);
        assert(n_dot == 4U);
        for (size_t i = 0; i < n_dot; i++) {
            float standalone = vec_dot_product(a, vec_get_vector(store, hits[i].id), dim);
            assert(approx_equal(hits[i].score, standalone, eps));
            if (i + 1U < n_dot) {
                assert(hits[i].score >= hits[i + 1U].score);
            }
        }

        vec_destroy(store);
    }
}


/* ===================== Review fixes: regression tests ===================== */

/* Reference comparator mirroring the documented ordering (NaN last, ties by ID). */
static int ref_better(SearchResult a, SearchResult b, int higher_is_better) {
    int a_nan = isnan(a.score) ? 1 : 0;
    int b_nan = isnan(b.score) ? 1 : 0;
    if (a_nan || b_nan) {
        if (a_nan != b_nan) {
            return b_nan;
        }
        return a.id < b.id;
    }
    if (a.score != b.score) {
        return higher_is_better ? (a.score > b.score) : (a.score < b.score);
    }
    return a.id < b.id;
}

static void test_non_finite_inputs_rejected(void) {
    const size_t dim = 3;
    VecStore* store = vec_create(2, dim);
    assert(store != NULL);

    const float ok[3]      = { 1.0f, 2.0f, 3.0f };
    const float has_nan[3] = { 1.0f, (float)NAN, 3.0f };
    const float has_inf[3] = { (float)INFINITY, 0.0f, 0.0f };
    const float has_ninf[3] = { 0.0f, 0.0f, -(float)INFINITY };

    assert(vec_add(store, has_nan, 1ULL) == -1);
    assert(vec_add(store, has_inf, 1ULL) == -1);
    assert(vec_add(store, has_ninf, 1ULL) == -1);
    assert(vec_count(store) == 0U);

    assert(vec_add(store, ok, 7ULL) == 0);
    assert(vec_count(store) == 1U);

    /* Batch is all-or-nothing: a NaN in the last row rejects the whole batch. */
    float batch[4 * 3];
    for (size_t i = 0; i < 4U * dim; i++) {
        batch[i] = (float)i * 0.5f;
    }
    batch[11] = (float)NAN;
    assert(vec_add_batch(store, batch, NULL, 4U) == -1);
    assert(vec_count(store) == 1U);
    assert(vec_capacity(store) == 2U); /* nothing was reallocated either */

    /* Update with non-finite data leaves the slot untouched. */
    assert(vec_update(store, 0U, has_nan, 99ULL) == -1);
    const float* v0 = vec_get_vector(store, 0U);
    assert(v0[0] == 1.0f && v0[1] == 2.0f && v0[2] == 3.0f);
    uint64_t m0 = 0;
    assert(vec_get_mask(store, 0U, &m0) == 0 && m0 == 7ULL);

    /* Non-finite queries return no results instead of NaN-ranked garbage. */
    SearchResult res[2];
    assert(vec_search(store, has_nan, 0ULL, 0ULL, METRIC_COSINE, 2U, res) == 0U);
    assert(vec_search(store, has_inf, 0ULL, 0ULL, METRIC_EUCLIDEAN, 2U, res) == 0U);
    assert(vec_search(store, has_ninf, 0ULL, 0ULL, METRIC_DOT, 2U, res) == 0U);
    assert(vec_search(store, ok, 0ULL, 0ULL, METRIC_DOT, 2U, res) == 1U);

    vec_destroy(store);

    /* .vbin files containing NaN are rejected on load. */
    const char* path = "build/test_vbin_nan.vbin";
    uint8_t     buf[24 + 2 * 4 + 8];
    pack_vbin_header(buf, "VCOR", 1U, 2U, 1U);
    const float payload[2] = { 1.0f, (float)NAN };
    memcpy(buf + 24, payload, sizeof(payload)); /* test host is little-endian */
    memset(buf + 32, 0, 8);
    write_raw_bytes(path, buf, sizeof(buf));
    assert(vec_load(path) == NULL);
    assert(remove(path) == 0);
}

static void test_nan_scores_rank_last(void) {
    /*
     * Finite-but-huge inputs can still overflow to inf/NaN inside the kernels.
     * Such hits must rank LAST, never first (the original heap let a NaN stick at #1).
     */
    const size_t dim = 2;
    VecStore* store = vec_create(0, dim);
    assert(store != NULL);

    const float normal0[2] = { 1.0f, 0.0f };
    const float huge[2]    = { 3.0e38f, 3.0e38f };
    const float normal1[2] = { 0.9f, 0.1f };
    const float normal2[2] = { 0.0f, 1.0f };
    assert(vec_add(store, normal0, 0ULL) == 0);
    assert(vec_add(store, huge, 0ULL) == 0);
    assert(vec_add(store, normal1, 0ULL) == 0);
    assert(vec_add(store, normal2, 0ULL) == 0);

    SearchResult res[4];

    /* Cosine: ||huge|| overflows to inf, dot overflows to inf -> inf/inf = NaN. */
    const float q_cos[2] = { 1.0f, 1.0f };
    size_t n = vec_search(store, q_cos, 0ULL, 0ULL, METRIC_COSINE, 4U, res);
    assert(n == 4U);
    assert(res[3].id == 1U && isnan(res[3].score));
    for (size_t i = 0; i < 3U; i++) {
        assert(!isnan(res[i].score));
    }
    n = vec_search(store, q_cos, 0ULL, 0ULL, METRIC_COSINE, 1U, res);
    assert(n == 1U && res[0].id != 1U && !isnan(res[0].score));

    /* Dot: 9e76 + (-9e76) -> inf + -inf = NaN. */
    const float q_dot[2] = { 3.0e38f, -3.0e38f };
    n = vec_search(store, q_dot, 0ULL, 0ULL, METRIC_DOT, 4U, res);
    assert(n == 4U);
    assert(res[3].id == 1U && isnan(res[3].score));
    n = vec_search(store, q_dot, 0ULL, 0ULL, METRIC_DOT, 2U, res);
    assert(n == 2U && !isnan(res[0].score) && !isnan(res[1].score));

    vec_destroy(store);

    /* Randomized: many NaN-producing rows mixed in; compare against a reference sort. */
    const size_t rows = 300;
    VecStore* mixed = vec_create(0, dim);
    assert(mixed != NULL);
    uint32_t seed = 12345U;
    for (size_t i = 0; i < rows; i++) {
        seed = seed * 1103515245U + 12345U;
        float v[2];
        if (seed % 7U == 0U) {
            v[0] = 3.0e38f;
            v[1] = 3.0e38f;
        } else {
            v[0] = (float)((seed >> 8) % 1000U) / 500.0f - 1.0f;
            v[1] = (float)((seed >> 18) % 1000U) / 500.0f - 1.0f;
        }
        assert(vec_add(mixed, v, 0ULL) == 0);
    }
    SearchResult all[300];
    SearchResult top[25];
    const MetricType metrics[2] = { METRIC_COSINE, METRIC_DOT };
    for (size_t m = 0; m < 2U; m++) {
        const float* q = (metrics[m] == METRIC_COSINE) ? q_cos : q_dot;
        for (size_t i = 0; i < rows; i++) {
            const float* v = vec_get_vector(mixed, i);
            all[i].id    = (uint32_t)i;
            all[i].score = (metrics[m] == METRIC_COSINE) ? vec_cosine_similarity(q, v, dim)
                                                         : vec_dot_product(q, v, dim);
        }
        /* insertion sort with the reference comparator */
        for (size_t i = 1; i < rows; i++) {
            SearchResult key = all[i];
            size_t j = i;
            while (j > 0 && ref_better(key, all[j - 1U], 1)) {
                all[j] = all[j - 1U];
                j--;
            }
            all[j] = key;
        }
        size_t got = vec_search(mixed, q, 0ULL, 0ULL, metrics[m], 25U, top);
        assert(got == 25U);
        for (size_t i = 0; i < got; i++) {
            assert(top[i].id == all[i].id);
            assert(!isnan(top[i].score));
        }
    }
    vec_destroy(mixed);
}

static void test_cached_norms_match_standalone(void) {
    const size_t dim = 37; /* odd: exercises SIMD tail */
    VecStore* store = vec_create(2, dim);
    assert(store != NULL);

    float rows[50 * 37];
    for (size_t i = 0; i < 50U * dim; i++) {
        rows[i] = sinf((float)i * 0.37f) * (float)((i % 11U) + 1U);
    }
    /* zero vector in slot 10 */
    memset(&rows[10 * dim], 0, dim * sizeof(float));

    assert(vec_add_batch(store, rows, NULL, 25U) == 0);
    for (size_t i = 25; i < 50U; i++) {
        assert(vec_add(store, &rows[i * dim], 0ULL) == 0);
    }

    float q[37];
    for (size_t j = 0; j < dim; j++) {
        q[j] = cosf((float)j * 0.91f);
    }

    const char* path = "build/test_cached_norms.vbin";
    SearchResult res[50];

    for (int pass = 0; pass < 3; pass++) {
        VecStore* s = store;
        if (pass == 1) {
            /* modify a few rows in place, norms must follow */
            float upd[37];
            for (size_t j = 0; j < dim; j++) {
                upd[j] = (float)j - 18.0f;
            }
            assert(vec_update(store, 3U, upd, 0ULL) == 0);
            assert(vec_update(store, 10U, upd, 0ULL) == 0); /* zero vector becomes non-zero */
            assert(vec_update(store, 11U, vec_get_vector(store, 11U), 5ULL) == 0); /* aliasing */
            float zeros[37] = { 0 };
            assert(vec_update(store, 20U, zeros, 0ULL) == 0); /* non-zero becomes zero */
        }
        if (pass == 2) {
            assert(vec_save(store, path) == 0);
            s = vec_load(path);
            assert(s != NULL);
        }
        size_t n = vec_search(s, q, 0ULL, 0ULL, METRIC_COSINE, 50U, res);
        assert(n == 50U);
        for (size_t i = 0; i < n; i++) {
            float standalone = vec_cosine_similarity(q, vec_get_vector(s, res[i].id), dim);
            assert(float_bits_equal(res[i].score, standalone));
        }
        if (pass == 2) {
            vec_destroy(s);
            assert(remove(path) == 0);
        }
    }
    vec_destroy(store);
}

static void test_add_batch_and_update(void) {
    const size_t dim = 4;
    VecStore* store = vec_create(0, dim);
    assert(store != NULL);

    assert(vec_add_batch(store, NULL, NULL, 0U) == 0); /* no-op */
    assert(vec_add_batch(store, NULL, NULL, 3U) == -1);
    assert(vec_add_batch(NULL, NULL, NULL, 0U) == -1);
    assert(vec_count(store) == 0U);

    /* One big batch jumps straight past several doublings. */
    const size_t n = 1000;
    float*    rows  = (float*)malloc(n * dim * sizeof(float));
    uint64_t* masks = (uint64_t*)malloc(n * sizeof(uint64_t));
    assert(rows != NULL && masks != NULL);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < dim; j++) {
            rows[i * dim + j] = (float)(i + 1U) * 0.001f + (float)j;
        }
        masks[i] = (uint64_t)i;
    }
    assert(vec_add_batch(store, rows, masks, n) == 0);
    assert(vec_count(store) == n);
    assert(vec_capacity(store) >= n);
    for (size_t i = 0; i < n; i += 97U) {
        assert(memcmp(vec_get_vector(store, i), &rows[i * dim], dim * sizeof(float)) == 0);
        uint64_t m = 0;
        assert(vec_get_mask(store, i, &m) == 0 && m == (uint64_t)i);
    }

    /* NULL masks => zero masks; IDs continue from the old count. */
    assert(vec_add_batch(store, rows, NULL, 3U) == 0);
    assert(vec_count(store) == n + 3U);
    uint64_t m_last = 1;
    assert(vec_get_mask(store, n + 2U, &m_last) == 0 && m_last == 0ULL);

    /* Update bounds & semantics. */
    const float up[4] = { 9.0f, 9.0f, 9.0f, 9.0f };
    assert(vec_update(store, n + 3U, up, 1ULL) == -1);
    assert(vec_update(NULL, 0U, up, 1ULL) == -1);
    assert(vec_update(store, 0U, NULL, 1ULL) == -1);
    assert(vec_update(store, 500U, up, 1ULL << 40U) == 0);
    SearchResult hit[1];
    assert(vec_search(store, up, 1ULL << 40U, 0ULL, METRIC_EUCLIDEAN, 1U, hit) == 1U);
    assert(hit[0].id == 500U && hit[0].score == 0.0f);

    free(rows);
    free(masks);
    vec_destroy(store);
}

static void test_search_range_merge(void) {
    const size_t dim = 8;
    const size_t n   = 503;
    VecStore* store = vec_create(0, dim);
    assert(store != NULL);
    uint32_t seed = 7U;
    for (size_t i = 0; i < n; i++) {
        float v[8];
        for (size_t j = 0; j < dim; j++) {
            seed = seed * 1664525U + 1013904223U;
            v[j] = (float)(seed >> 9) / 4194304.0f - 1.0f;
        }
        /* Duplicate some rows so ties must be broken by ID across chunks. */
        if (i % 50U == 49U) {
            memcpy(v, vec_get_vector(store, i - 1U), sizeof(v));
        }
        assert(vec_add(store, v, (uint64_t)(i % 3U)) == 0);
    }
    const float q[8] = { 0.1f, -0.2f, 0.3f, 0.4f, -0.5f, 0.6f, 0.7f, -0.8f };

    /* Invalid ranges */
    SearchResult tmp[4];
    assert(vec_search_range(store, q, 0ULL, 0ULL, METRIC_DOT, 5U, 5U, 4U, tmp) == 0U);
    assert(vec_search_range(store, q, 0ULL, 0ULL, METRIC_DOT, 6U, 5U, 4U, tmp) == 0U);
    assert(vec_search_range(store, q, 0ULL, 0ULL, METRIC_DOT, 0U, n + 1U, 4U, tmp) == 0U);
    assert(vec_search_range(store, q, 0ULL, 0ULL, METRIC_DOT, 0U, n, 4U, tmp) == 4U);

    const MetricType metrics[3] = { METRIC_COSINE, METRIC_EUCLIDEAN, METRIC_DOT };
    const size_t     k          = 20;
    for (size_t m = 0; m < 3U; m++) {
        for (uint64_t req = 0; req < 2U; req++) {
            SearchResult full[20];
            size_t nf = vec_search(store, q, req, 0ULL, metrics[m], k, full);
            assert(nf == k);

            /* 4 uneven chunks, merged with the reference comparator. */
            const size_t bounds[5] = { 0, 1, 170, 400, n };
            SearchResult merged[80];
            size_t total = 0;
            for (size_t c = 0; c < 4U; c++) {
                total += vec_search_range(store, q, req, 0ULL, metrics[m], bounds[c],
                                          bounds[c + 1U], k, merged + total);
            }
            int hib = (metrics[m] != METRIC_EUCLIDEAN);
            for (size_t i = 1; i < total; i++) {
                SearchResult key = merged[i];
                size_t j = i;
                while (j > 0 && ref_better(key, merged[j - 1U], hib)) {
                    merged[j] = merged[j - 1U];
                    j--;
                }
                merged[j] = key;
            }
            for (size_t i = 0; i < k; i++) {
                assert(merged[i].id == full[i].id);
                assert(float_bits_equal(merged[i].score, full[i].score));
            }
        }
    }
    vec_destroy(store);
}

static void test_vbin_on_disk_is_little_endian(void) {
    /* Byte-exact check of the payload, independent of the host's byte order. */
    const char* path = "build/test_vbin_le.vbin";
    VecStore* store = vec_create(0, 2U);
    assert(store != NULL);
    const float v0[2] = { 1.0f, -2.0f };       /* 0x3F800000, 0xC0000000 */
    const float v1[2] = { 0.5f, 3.0e-40f };    /* 0x3F000000, subnormal  */
    assert(vec_add(store, v0, 0x0102030405060708ULL) == 0);
    assert(vec_add(store, v1, 0x8000000000000001ULL) == 0);
    assert(vec_save(store, path) == 0);

    uint8_t bytes[24 + 16 + 16];
    FILE* fp = fopen(path, "rb");
    assert(fp != NULL);
    assert(fread(bytes, 1U, sizeof(bytes), fp) == sizeof(bytes));
    uint8_t extra = 0;
    assert(fread(&extra, 1U, 1U, fp) == 0U);
    assert(fclose(fp) == 0);

    const uint8_t expect_f0[4] = { 0x00, 0x00, 0x80, 0x3F };
    const uint8_t expect_f1[4] = { 0x00, 0x00, 0x00, 0xC0 };
    const uint8_t expect_f2[4] = { 0x00, 0x00, 0x00, 0x3F };
    assert(memcmp(bytes + 24, expect_f0, 4) == 0);
    assert(memcmp(bytes + 28, expect_f1, 4) == 0);
    assert(memcmp(bytes + 32, expect_f2, 4) == 0);
    uint32_t sub_bits = 0;
    memcpy(&sub_bits, &v1[1], 4);
    for (size_t b = 0; b < 4U; b++) {
        assert(bytes[36 + b] == (uint8_t)((sub_bits >> (8U * b)) & 0xFFU));
    }
    const uint8_t expect_m0[8] = { 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01 };
    const uint8_t expect_m1[8] = { 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80 };
    assert(memcmp(bytes + 40, expect_m0, 8) == 0);
    assert(memcmp(bytes + 48, expect_m1, 8) == 0);

    /* Round-trip through whichever I/O path this build uses. */
    VecStore* loaded = vec_load(path);
    assert(loaded != NULL && vec_count(loaded) == 2U);
    assert(memcmp(vec_get_vector(loaded, 1U), v1, sizeof(v1)) == 0);
    uint64_t m = 0;
    assert(vec_get_mask(loaded, 0U, &m) == 0 && m == 0x0102030405060708ULL);
    vec_destroy(loaded);

    /* A multi-chunk store (> 4 KiB payload) round-trips byte-identically. */
    VecStore* big = vec_create(0, 33U);
    assert(big != NULL);
    for (size_t i = 0; i < 300U; i++) {
        float row[33];
        for (size_t j = 0; j < 33U; j++) {
            row[j] = (float)(i * 33U + j) * 0.25f - 1000.0f;
        }
        assert(vec_add(big, row, (uint64_t)i * 0x9E3779B97F4A7C15ULL) == 0);
    }
    assert(vec_save(big, path) == 0);
    VecStore* big2 = vec_load(path);
    assert(big2 != NULL && vec_count(big2) == 300U);
    for (size_t i = 0; i < 300U; i++) {
        assert(memcmp(vec_get_vector(big, i), vec_get_vector(big2, i), 33U * sizeof(float)) == 0);
        uint64_t a = 0;
        uint64_t b = 1;
        assert(vec_get_mask(big, i, &a) == 0 && vec_get_mask(big2, i, &b) == 0 && a == b);
    }
    vec_destroy(big);
    vec_destroy(big2);
    vec_destroy(store);
    assert(remove(path) == 0);
}

static void test_count_limit(void) {
    /*
     * The real limit is UINT32_MAX vectors (IDs are uint32_t). That is impractical to
     * fill in a unit test, so `make test-limits` rebuilds with -DVECCORE_MAX_COUNT=40
     * and this test checks the boundary; in the normal build it only checks the header.
     */
    const char* path = "build/test_vbin_limit.vbin";
    assert(VECCORE_MAX_COUNT <= (size_t)UINT32_MAX);

    /* Header claiming more than VECCORE_MAX_COUNT vectors is rejected up front. */
    uint8_t hdr[24];
    pack_vbin_header(hdr, "VCOR", 1U, 1U, (uint64_t)VECCORE_MAX_COUNT + 1U);
    write_raw_bytes(path, hdr, sizeof(hdr));
    assert(vec_load(path) == NULL);
    assert(remove(path) == 0);

#if defined(VECCORE_LIMIT_TEST)
    const size_t limit = VECCORE_MAX_COUNT;
    assert(limit == 40U);
    assert(vec_create(limit + 1U, 2U) == NULL);
    VecStore* store = vec_create(0, 2U);
    assert(store != NULL);
    float v[2] = { 1.0f, 2.0f };
    for (size_t i = 0; i < limit - 5U; i++) {
        assert(vec_add(store, v, 0ULL) == 0);
    }
    float batch[2 * 6] = { 0 };
    assert(vec_add_batch(store, batch, NULL, 6U) == -1); /* would exceed by one */
    assert(vec_count(store) == limit - 5U);
    assert(vec_add_batch(store, batch, NULL, 5U) == 0);   /* exactly fills */
    assert(vec_count(store) == limit);
    assert(vec_add(store, v, 0ULL) == -1);
    assert(vec_count(store) == limit);
    assert(vec_capacity(store) <= limit);

    /* Saved file with exactly `limit` vectors loads; one more is rejected. */
    assert(vec_save(store, path) == 0);
    VecStore* loaded = vec_load(path);
    assert(loaded != NULL && vec_count(loaded) == limit);
    vec_destroy(loaded);

    const size_t over = limit + 1U;
    size_t bytes = 24U + over * 2U * sizeof(float) + over * sizeof(uint64_t);
    uint8_t* raw = (uint8_t*)calloc(1U, bytes);
    assert(raw != NULL);
    pack_vbin_header(raw, "VCOR", 1U, 2U, (uint64_t)over);
    write_raw_bytes(path, raw, bytes);
    free(raw);
    assert(vec_load(path) == NULL);
    assert(remove(path) == 0);
    vec_destroy(store);
#endif
}

int main(void) {
#if defined(VECCORE_LIMIT_TEST)
    /* Tiny-limit build (`make test-limits`): other suites legitimately exceed 40 vectors. */
    test_count_limit();
    printf("[VECCORE_MAX_COUNT=%zu] Count-limit suite passed!\n", (size_t)VECCORE_MAX_COUNT);
    return 0;
#endif
    test_create_and_destroy();
    test_add_and_read();
    test_realloc_growth();
    test_accessor_bounds();
    test_math_kernels_exact();
    test_zero_vector_edge_cases();
    test_bitmask_filtering();
    test_search_boundary_cases();
    test_vbin_round_trip();
    test_vbin_empty_store();
    test_vbin_errors_and_corruption();
    test_vec_blend();
    test_simd_tail_dimensions();
    test_non_finite_inputs_rejected();
    test_nan_scores_rank_last();
    test_cached_norms_match_standalone();
    test_add_batch_and_update();
    test_search_range_merge();
    test_vbin_on_disk_is_little_endian();
    test_count_limit();

#if defined(VECCORE_FORCE_PORTABLE_IO)
    printf("[portable byte-by-byte .vbin I/O path] ");
#endif
    printf("All 20 VecCore C11 unit test suites passed!\n");
    return 0;
}
