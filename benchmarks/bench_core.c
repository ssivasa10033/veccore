#if defined(__linux__) || defined(__APPLE__)
    #define _POSIX_C_SOURCE 200809L
#endif

#include "veccore.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BENCH_DIM          64U
#define BENCH_TOP_K        10U
#define BENCH_WARMUP       5U
#define BENCH_RUNS_DEFAULT 50U

/*
 * ~10% selectivity bitmask pattern spanning low and high 64-bit lanes:
 *   bit  0 (~50%), bit 16 (~50%), bit 34 (~50%) => ~12.5% match required
 *   bit 38 (~20%) excluded                      => ~10.0% overall pass rate
 */
#define REQ_MASK ((1ULL << 0U) | (1ULL << 16U) | (1ULL << 34U))
#define EXC_MASK (1ULL << 38U)

static volatile float g_bench_sink = 0.0f;

static uint64_t xorshift64star(uint64_t* state) {
    uint64_t x = *state;
    x ^= x >> 12U;
    x ^= x << 25U;
    x ^= x >> 27U;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float rand_float_sym(uint64_t* state) {
    /* Uniform in [-1.0f, 1.0f] with 24-bit precision */
    uint32_t bits = (uint32_t)(xorshift64star(state) >> 40U);
    return ((float)bits / 8388608.0f) - 1.0f;
}

static uint64_t rand_mask(uint64_t* state) {
    uint64_t r    = xorshift64star(state);
    uint64_t mask = 0ULL;
    if ((r & 1ULL) != 0ULL) {
        mask |= (1ULL << 0U);
    }
    if ((r & 2ULL) != 0ULL) {
        mask |= (1ULL << 16U);
    }
    if ((r & 4ULL) != 0ULL) {
        mask |= (1ULL << 34U);
    }
    if (((r >> 8U) % 5ULL) == 0ULL) {
        mask |= (1ULL << 38U);
    }
    /* Populate additional high/low bits for realism */
    mask |= ((r >> 16U) & 0x00FFULL) << 40U;
    return mask;
}

static double now_ms(void) {
#if defined(__linux__) || defined(__APPLE__)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) {
        return -1;
    }
    if (da > db) {
        return 1;
    }
    return 0;
}

typedef struct {
    double median_ms;
    double p95_ms;
    double qps;
} BenchStats;

static BenchStats run_bench(
    const VecStore* store,
    const float*    queries,
    size_t          num_queries,
    uint64_t        req_mask,
    uint64_t        exc_mask,
    MetricType      metric
) {
    SearchResult out[BENCH_TOP_K];
    float        acc = 0.0f;

    /* Warmup */
    for (size_t w = 0; w < BENCH_WARMUP; w++) {
        const float* q = &queries[(w % num_queries) * BENCH_DIM];
        size_t       n = vec_search(store, q, req_mask, exc_mask, metric, BENCH_TOP_K, out);
        if (n > 0) {
            acc += out[0].score;
        }
    }

    double* samples = (double*)malloc(num_queries * sizeof(double));
    if (samples == NULL) {
        fprintf(stderr, "OOM allocating timing samples\n");
        exit(1);
    }

    for (size_t i = 0; i < num_queries; i++) {
        const float* q  = &queries[i * BENCH_DIM];
        double       t0 = now_ms();
        size_t       n  = vec_search(store, q, req_mask, exc_mask, metric, BENCH_TOP_K, out);
        double       t1 = now_ms();
        samples[i]      = t1 - t0;
        if (n > 0) {
            acc += out[0].score;
        }
    }
    g_bench_sink = acc;

    qsort(samples, num_queries, sizeof(double), cmp_double);
    double median = (num_queries % 2U == 1U)
                  ? samples[num_queries / 2U]
                  : 0.5 * (samples[num_queries / 2U - 1U] + samples[num_queries / 2U]);
    size_t p95_idx = (size_t)((double)(num_queries - 1U) * 0.95);
    double p95     = samples[p95_idx];

    free(samples);

    BenchStats stats = {
        .median_ms = median,
        .p95_ms    = p95,
        .qps       = (median > 0.0) ? (1000.0 / median) : 0.0
    };
    return stats;
}

static VecStore* build_synthetic_store(size_t count, uint64_t seed) {
    VecStore* store = vec_create(count, BENCH_DIM);
    if (store == NULL) {
        fprintf(stderr, "Failed to create VecStore(count=%zu)\n", count);
        exit(1);
    }

    float    vec[BENCH_DIM];
    uint64_t rng = seed;
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < BENCH_DIM; j++) {
            vec[j] = rand_float_sym(&rng);
        }
        uint64_t mask = rand_mask(&rng);
        if (vec_add(store, vec, mask) != 0) {
            fprintf(stderr, "vec_add failed at %zu\n", i);
            vec_destroy(store);
            exit(1);
        }
    }
    return store;
}

static float* build_queries(size_t num_queries, uint64_t seed) {
    float* queries = (float*)malloc(num_queries * BENCH_DIM * sizeof(float));
    if (queries == NULL) {
        fprintf(stderr, "Failed to allocate queries\n");
        exit(1);
    }
    uint64_t rng = seed;
    for (size_t i = 0; i < num_queries * BENCH_DIM; i++) {
        queries[i] = rand_float_sym(&rng);
    }
    return queries;
}

int main(int argc, char** argv) {
    const char* label     = "release";
    int         simd_only = 0;
    size_t      runs      = BENCH_RUNS_DEFAULT;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--label") == 0 && i + 1 < argc) {
            label = argv[++i];
        } else if (strcmp(argv[i], "--simd-only") == 0) {
            simd_only = 1;
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            long parsed = strtol(argv[++i], NULL, 10);
            if (parsed > 0) {
                runs = (size_t)parsed;
            }
        }
    }

    float* queries = build_queries(runs, 0xCAFEBABE12345678ULL);

    if (simd_only) {
        VecStore*  store   = build_synthetic_store(50000U, 0x123456789ABCDEF0ULL);
        BenchStats cos_u   = run_bench(store, queries, runs, 0ULL, 0ULL, METRIC_COSINE);
        BenchStats cos_f   = run_bench(store, queries, runs, REQ_MASK, EXC_MASK, METRIC_COSINE);
        BenchStats l2_u    = run_bench(store, queries, runs, 0ULL, 0ULL, METRIC_EUCLIDEAN);
        BenchStats dot_u   = run_bench(store, queries, runs, 0ULL, 0ULL, METRIC_DOT);
        printf(
            "| `%s` | %.3f ms | %.0f | %.3f ms | %.3f ms | %.3f ms |\n",
            label,
            cos_u.median_ms,
            cos_u.qps,
            cos_f.median_ms,
            l2_u.median_ms,
            dot_u.median_ms
        );
        vec_destroy(store);
        free(queries);
        return 0;
    }

    const size_t sizes[3] = { 1000U, 10000U, 50000U };

    printf("### Native C11 Kernel Benchmark (`vec_search`, %uD, Top-%u, %zu queries, no FFI)\n\n",
           BENCH_DIM, BENCH_TOP_K, runs);
    printf("| Dataset Size | Cosine Unfiltered (ms) | QPS | Cosine Filtered ~10%% (ms) | L2 Unfiltered (ms) | Dot Unfiltered (ms) |\n");
    printf("| ---: | ---: | ---: | ---: | ---: | ---: |\n");

    for (size_t s = 0; s < 3U; s++) {
        size_t     n     = sizes[s];
        VecStore*  store = build_synthetic_store(n, 0x123456789ABCDEF0ULL + (uint64_t)s);
        BenchStats cos_u = run_bench(store, queries, runs, 0ULL, 0ULL, METRIC_COSINE);
        BenchStats cos_f = run_bench(store, queries, runs, REQ_MASK, EXC_MASK, METRIC_COSINE);
        BenchStats l2_u  = run_bench(store, queries, runs, 0ULL, 0ULL, METRIC_EUCLIDEAN);
        BenchStats dot_u = run_bench(store, queries, runs, 0ULL, 0ULL, METRIC_DOT);

        printf(
            "| %zu | %.3f (p95 %.3f) | %.0f | %.3f | %.3f | %.3f |\n",
            n,
            cos_u.median_ms,
            cos_u.p95_ms,
            cos_u.qps,
            cos_f.median_ms,
            l2_u.median_ms,
            dot_u.median_ms
        );
        vec_destroy(store);
    }

    free(queries);
    return 0;
}
