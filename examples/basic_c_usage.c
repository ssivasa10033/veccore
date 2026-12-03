#include "veccore.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* 64-bit attribute flags demonstrating dual-mode bitwise pre-filtering */
#define TAG_SYSTEMS    (1ULL << 0U)
#define TAG_BACKEND    (1ULL << 1U)
#define TAG_DEPRECATED (1ULL << 62U) /* High bit above 32-bit width */

int main(void) {
    const size_t dim = 4U;
    const char*  names[4] = {
        "systems_kernel",
        "distributed_kv",
        "hybrid_engine",
        "legacy_proxy"
    };

    /* 1. Create a contiguous VecStore and ingest 4 vectors + 64-bit masks */
    VecStore* store = vec_create(4U, dim);
    assert(store != NULL);

    const float v0[4] = { 1.0f, 0.2f, 0.9f, 0.1f };
    const float v1[4] = { 0.2f, 1.0f, 0.1f, 0.9f };
    const float v2[4] = { 0.6f, 0.6f, 0.5f, 0.5f }; /* Exact 50/50 bridge */
    const float v3[4] = { 0.6f, 0.6f, 0.5f, 0.5f }; /* Same vector, but deprecated */

    assert(vec_add(store, v0, TAG_SYSTEMS) == 0);
    assert(vec_add(store, v1, TAG_BACKEND | TAG_SYSTEMS) == 0);
    assert(vec_add(store, v2, TAG_SYSTEMS | TAG_BACKEND) == 0);
    assert(vec_add(store, v3, TAG_SYSTEMS | TAG_DEPRECATED) == 0);

    /* 2. Blend vector 0 and vector 1 (50/50 convex midpoint) */
    float midpoint[4] = { 0.0f };
    assert(vec_blend(store, 0U, 1U, 0.5f, midpoint) == 0);

    /* 3. Filtered Top-K search: require TAG_SYSTEMS, exclude TAG_DEPRECATED */
    SearchResult hits[3];
    size_t found = vec_search(
        store,
        midpoint,
        TAG_SYSTEMS,
        TAG_DEPRECATED,
        METRIC_COSINE,
        3U,
        hits
    );
    assert(found == 3U);
    assert(hits[0].id == 2U); /* hybrid_engine ranks #1; legacy_proxy excluded */

    printf("VecCore C11 Embed Example (dim=%zu, count=%zu)\n", vec_dim(store), vec_count(store));
    for (size_t i = 0; i < found; i++) {
        printf("  #%zu  id=%u  %-15s  cosine=%.4f\n",
               i + 1U, hits[i].id, names[hits[i].id], hits[i].score);
    }

    /* 4. Binary .vbin persistence round-trip */
    const char* tmp_path = "build/example_basic.vbin";
    assert(vec_save(store, tmp_path) == 0);
    VecStore* reloaded = vec_load(tmp_path);
    assert(reloaded != NULL);
    assert(vec_count(reloaded) == vec_count(store));
    assert(vec_dim(reloaded) == vec_dim(store));
    printf("Binary .vbin round-trip verified (%zu vectors x %zuD).\n",
           vec_count(reloaded), vec_dim(reloaded));

    /* 5. Deterministic cleanup */
    assert(remove(tmp_path) == 0);
    vec_destroy(reloaded);
    vec_destroy(store);
    return 0;
}
