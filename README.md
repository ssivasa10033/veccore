# VecCore

**A zero-dependency C11 in-memory vector search engine with a zero-copy Python `ctypes` FFI—achieving 249x–398x speedups over pure Python and up to 3.55x faster latency than single-threaded NumPy on L2 and 64-bit bitmask-filtered queries.**

[![CI](https://github.com/ssivasa10033/veccore/actions/workflows/ci.yml/badge.svg)](https://github.com/ssivasa10033/veccore/actions/workflows/ci.yml)
![C11](https://img.shields.io/badge/C-C11%20Zero%20Deps-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B%20ctypes%20FFI-3776AB)
![Memory Safety](https://img.shields.io/badge/Memory-ASan%20%2B%20UBSan%20%2B%20Valgrind%200%20Leaks-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

`VecCore` stores dense `float32` embeddings in a single contiguous heap arena, pre-filters candidates with 64-bit `uint64_t` bitmasks before touching floating-point math, computes Top-K hits in-place with zero per-query heap allocations, and loads datasets in milliseconds via a custom `.vbin` binary format. While completely domain-agnostic, it ships with a flagship **Cuisine & Flavor Genetics** dataset (62 world cuisines & ingredients, 16-D sensory vectors, 36 attribute/compound/allergen bit flags) and an interactive fusion-blending CLI.

---

## How VecCore Works

Every indexed item is stored as two tiny, flat pieces of data: a **dense vector** of `float32` numbers (a numeric fingerprint—for example, a 16-D "Flavor DNA" where `Sri Lankan Tamil` scores `pungent_heat=0.92`, `warm_spice=0.90`, `smoky_roasted=0.78`) and a **64-bit `uint64_t` bitmask** packing up to 64 boolean tags (such as `VEGAN`, `LINALOOL`, or `CONTAINS_NUTS`).

When you run a query, `vec_search()` executes a tight three-stage pipeline directly in C11:

1. **Bitmask Gatekeeper:** Evaluates `(mask & req) == req && (mask & exc) == 0` in 2 bitwise CPU instructions, skipping non-matching candidates *before* any floating-point math runs.
2. **Similarity Judge:** Scores surviving vectors across contiguous RAM using **Cosine** (angle/ratio), **Euclidean L2** (absolute distance), or **Dot Product** via 8-lane SIMD-friendly kernels.
3. **Bounded Top-K Leaderboard:** Maintains only the best `K` hits in a fixed-size in-place heap (zero per-query `malloc()`), then heapsorts the winners into descending relevance order.

To discover **"bridge" items** connecting two concepts, `vec_blend()` computes a convex midpoint in C (`weight_a * A + (1 - weight_a) * B`) and feeds that blended vector straight into `vec_search()`—surfacing ingredients or items that naturally link both profiles.

---

## Benchmarks

> **Environment:** `Linux 6.18.58 (x86_64, Docker Desktop / WSL2)`, `AMD Ryzen 9 5900X` (`avx2, fma`), `GCC 14.2.0` (`-O3 -march=native -fno-math-errno`), `Python 3.11.18`, `NumPy 2.4.6` (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` pinned prior to import for apples-to-apples single-core comparison), `dim=64`, `top_k=10`. All engines are verified for Top-K ID and `float32` score parity prior to timing.

![VecCore C11 vs. NumPy 1T and Pure Python Benchmark Comparison](docs/charts/benchmark_comparison.png)

### Unfiltered Cosine Similarity Top-10 (`64D`)

| Dataset Size | Pure Python (ms) | NumPy 1T (ms) | VecCore C11 FFI (ms) | VecCore QPS | Speedup vs. Python | vs. NumPy 1T |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3.683 | 0.028 | **0.026** (p95 0.028) | 39,143 | **144.2x** | **1.11x** |
| 10,000 | 37.616 | 0.082 | **0.150** (p95 0.159) | 6,679 | **251.2x** | 0.55x |
| 50,000 | 183.644 | 0.332 | **0.738** (p95 0.777) | 1,355 | **248.9x** | 0.45x |

### 64-Bit Bitmask-Filtered Cosine Top-10 (~10% Selectivity, `64D`)

| Dataset Size | Pure Python (ms) | NumPy 1T (ms) | VecCore C11 FFI (ms) | VecCore QPS | Speedup vs. Python | vs. NumPy 1T |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.477 | 0.033 | **0.014** (p95 0.014) | 74,047 | **35.4x** | **2.48x** |
| 10,000 | 4.619 | 0.119 | **0.069** (p95 0.085) | 14,552 | **67.2x** | **1.73x** |
| 50,000 | 22.638 | 0.197 | **0.169** (p95 0.180) | 5,923 | **134.1x** | **1.17x** |

### All Metrics at 50,000 Vectors × `64D` (Top-10)

| Metric | Mode | Pure Python (ms) | NumPy 1T (ms) | VecCore C11 FFI (ms) | VecCore QPS | Speedup vs. Python | vs. NumPy 1T |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosine | Unfiltered | 227.473 | 0.339 | 0.755 | 1,324 | **301.1x** | 0.45x |
| Cosine | Filtered (~10%) | 27.727 | 0.198 | **0.175** | 5,724 | **158.7x** | **1.13x** |
| Euclidean (L2) | Unfiltered | 192.657 | 1.715 | **0.484** | 2,068 | **398.4x** | **3.55x** |
| Euclidean (L2) | Filtered (~10%) | 24.473 | 0.307 | **0.127** | 7,866 | **192.5x** | **2.41x** |
| Dot Product | Unfiltered | 129.133 | 0.292 | 0.424 | 2,358 | **304.5x** | 0.69x |
| Dot Product | Filtered (~10%) | 17.779 | 0.172 | **0.116** | 8,585 | **152.6x** | **1.48x** |

### SIMD & Compiler Optimization Scaling (`50,000 × 64D`, Native C11)

![VecCore SIMD and Compiler Optimization Scaling](docs/charts/simd_scaling.png)

| Build Flags | Cosine Unfiltered | Cosine QPS | Cosine Filtered (~10%) | L2 Unfiltered | Dot Unfiltered |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `-O0` | 12.314 ms | 81 | 1.239 ms | 7.735 ms | 6.877 ms |
| `-O2` | 0.744 ms | 1,345 | 0.178 ms | 0.388 ms | 0.345 ms |
| `-O3 -march=native -fno-math-errno` | **0.666 ms** | **1,501** | **0.178 ms** | **0.323 ms** | **0.276 ms** |

### Key Engineering Takeaways

- **Why VecCore beats 1T NumPy on bitmask-filtered search (`1.13x–2.48x`):** VecCore evaluates `(mask & required) == required && (mask & excluded) == 0` in two bitwise instructions before executing any floating-point math, skipping ~90% of vectors in place. NumPy must build a boolean mask and allocate/copy a fancy-indexed submatrix (`matrix[candidate_ids]`) on every filtered query.
- **Why VecCore beats 1T NumPy on Euclidean L2 (`3.55x` unfiltered, `2.41x` filtered):** VecCore computes fused single-pass squared L2 directly in registers and defers `sqrtf()` to only the final `K` winning results, avoiding NumPy's temporary `(N, D)` difference matrix allocation (`sub_mat - query`).
- **Why OpenBLAS SGEMV leads unfiltered Cosine & Dot at 50k:** NumPy delegates `X @ q` to hand-tuned OpenBLAS assembly SGEMV (and reuses precomputed row norms for Cosine), whereas VecCore runs portable pure C11 without storing auxiliary norm tables.
- **Strict IEEE-754 SIMD via loop fission (no `-ffast-math`):** To keep `isfinite()`, `NaN`, and `Inf` validation intact, VecCore avoids `-ffast-math` and instead accumulates into 8 independent `float32` lanes (`dot_kernel`, `l2_sq_kernel`). Profiling `-O3` assembly caught a GCC 14 register-spilling regression when accumulating `dot` and `norm_b_sq` simultaneously; loop-fissioning Cosine into two `dot_kernel` passes (second pass hits L1 cache) cut 50k Cosine latency **4.2x** (`2.788 ms → 0.666 ms`) with verified 32-byte AVX2 vectorization (`-fopt-info-vec-optimized`).
- **FFI boundary overhead:** Comparing native C `vec_search` (`0.015 / 0.140 / 0.676 ms` at `1k / 10k / 50k`) against Python `ctypes` FFI (`0.026 / 0.150 / 0.738 ms`) isolates Python FFI overhead to **~10–11 µs per query** (<10% at scale).
- **Regenerating charts:** Install `matplotlib` (`pip install matplotlib`) and run `python3 scripts/plot_benchmarks.py` (optionally passing `--json` from `benchmarks/bench_search.py --json`).

---

## Architecture & Systems Highlights

```text
[ data/flavors.json ]
          │
          ▼  scripts/build_flavor_db.py (schema & uint64 bitmask compiler)
[ data/flavors.vbin ]  ──►  24B Header ("VCOR" | v1 | dim | count) + float[N*D] + uint64[N]
          │
          ▼  vec_load() (3 fread calls straight into contiguous heap arena)
[ libveccore.so / .dylib / veccore.dll ]
          ├── Contiguous float* arena + uint64_t* bitmasks (realloc 2x growth)
          ├── 64-bit bitwise pre-filter: (mask & req) == req && (mask & exc) == 0
          ├── Static restrict 8-lane SIMD kernels (function-pointer dispatch)
          └── Zero-alloc bounded Top-K heap + in-place heapsort
          │
          ▼  python/veccore.py (strict ctypes argtypes/restype, zero-copy NumPy, context manager)
[ python/cli.py & benchmarks/bench_search.py ]
```

- **Contiguous Memory Arena:** All vectors live in a single flat `float*` allocation (`data[i * dim + j]`) paired with a flat `uint64_t* masks` array, maximizing L1/L2 hardware prefetch locality and freeing the store with one `free()` per buffer. Overflow-checked `realloc` doubling gives amortized $O(1)$ insertion without leaking buffers on OOM.
- **Opaque Pointer Encapsulation (`typedef struct VecStore VecStore;`):** Public [`include/veccore.h`](include/veccore.h) exposes zero struct internals, enforcing ABI stability and preventing callers from corrupting internal invariants.
- **Function-Pointer Metric Polymorphism:** `vec_search()` resolves its internal `SearchKernelFn` pointer once outside the scan loop (`METRIC_COSINE`, `METRIC_EUCLIDEAN`, `METRIC_DOT`), hoisting `query_norm` and struct fields out of the hot path.
- **64-Bit Bitwise Filtering (`uint64_t`):** Packs up to 64 sensory, aromatic compound, and dietary/allergen flags into 8 bytes per item for dual-mode `required_mask` + `excluded_mask` pre-filtering.
- **Strict `.vbin` v1 Binary Serialization:** Little-endian 24-byte unpadded header (`"VCOR"`, version `1`, `uint64_t dim`, `uint64_t count`) with pre-allocation exact file-size validation, rejecting truncated files, trailing garbage, and overflowed headers cleanly.
- **Zero-Copy Python `ctypes` FFI:** Explicit `argtypes`/`restype` bindings for all 14 exported symbols, zero-copy pointer passing for C-contiguous `np.float32` arrays, pure-Python sequence fallback, and deterministic C memory cleanup via `with VecStore(...) as store:`.

---

## Quickstart & Build Instructions

### Linux / macOS (Native)

```bash
# 1. Build optimized shared library (-O3 -march=native -fno-math-errno)
make shared

# Optional portable release build (without -march=native):
# make shared RELEASE_OPT="-O3 -fno-math-errno"

# 2. Compile the Cuisine & Flavor Genetics dataset to data/flavors.vbin & verify via C FFI
python3 scripts/build_flavor_db.py --verify

# 3. Launch the interactive Flavor Genetics CLI (or run one-shot queries)
python3 python/cli.py
python3 python/cli.py blend sri_lankan_tamil brazilian --top-k 5
```

### Testing & Benchmarking

```bash
# Optional dev dependencies for pytest and NumPy benchmarks (runtime has zero external deps)
pip install -r requirements-dev.txt

make asan                                               # C unit tests under ASan + UBSan + LSan
make valgrind                                           # C unit tests under Valgrind Memcheck
python3 -m pytest tests/test_python.py tests/test_phase5.py -v  # Full Python FFI + CLI suite
make bench                                              # Native C + Python/NumPy/VecCore benchmarks
make bench-simd                                         # -O0 vs -O2 vs -O3 SIMD report
make clean                                              # Remove build/ and shared libraries
```

### Windows (MSYS2 / MinGW-w64) & Reproducible Docker Run

On Windows with MinGW-w64 (`gcc` + `make` in MSYS2 / Git Bash), `Makefile` auto-detects `OS=Windows_NT` and compiles `veccore.dll` with `-DVECCORE_BUILDING_DLL`.

> **Shell path note:** Use `$(pwd)` in bash/zsh/macOS, or replace `$(pwd)` with `${PWD}` in Windows PowerShell.

**Quick-Try Interactive CLI in Docker** *(zero `pip install` needed—pure C11 + Python stdlib)*:

```bash
docker run --rm -it -v "$(pwd):/work" -w /work python:3.11-slim bash -c '
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends gcc libc6-dev make >/dev/null &&
  make shared &&
  python3 scripts/build_flavor_db.py --verify &&
  python3 python/cli.py
'
```

**Full Verification & Benchmark Sweep in Docker** *(ASan + Valgrind + `pytest` + SIMD & Python/NumPy benchmarks)*:

```bash
docker run --rm --cap-add=SYS_PTRACE -v "$(pwd):/work" -w /work python:3.11-slim bash -c '
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends gcc libc6-dev make valgrind >/dev/null &&
  pip install -q --no-cache-dir -r requirements-dev.txt &&
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 make asan &&
  make valgrind &&
  make shared &&
  python3 scripts/build_flavor_db.py --verify &&
  python3 -m pytest tests/test_python.py tests/test_phase5.py -v &&
  make bench-simd &&
  make bench &&
  make clean
'
```

---

## Cuisine & Flavor Genetics CLI Demo

The flagship demo indexes 14 world cuisines and 48 culinary ingredients across 16 sensory axes and 36 64-bit tags (sensory traits, aroma compounds like `LINALOOL`/`EUGENOL`/`CURCUMIN`, and dietary/allergen flags like `VEGAN`, `CONTAINS_NUTS`, `ALLIUM`). Run `python3 python/cli.py` for the interactive `veccore>` REPL, or pass any command directly for one-shot execution (supports fuzzy `"Did you mean...?"` suggestions on typos, plus comma-separated or repeatable `--require`/`--exclude` flags).

### CLI Command Reference

| Command | Key Flags & Defaults | Description |
| :--- | :--- | :--- |
| `search <item>` | `--top-k`/`-k N` (`5`), `--metric`/`-m cosine\|euclidean\|dot` (`cosine`), `--require`/`-r TAG,...`, `--exclude`/`-x TAG,...`, `--only ingredients\|cuisines\|all` (`all`), `--include-self` | Find nearest neighbors in 16-D flavor space with 64-bit bitmask pre-filtering. |
| `blend <item_a> <item_b>` | `--weight`/`-w W` (`0.5`), `--top-k`/`-k N` (`5`), `--metric`/`-m`, `--require`/`-r`, `--exclude`/`-x`, `--include-cuisines` | Compute C-accelerated convex fusion `W*A + (1-W)*B` and find bridge ingredients (pass `--include-cuisines` to include cuisines). |
| `filter` | `--require TAG,...`, `--exclude TAG,...`, `--limit N` (`20`) | Inspect all items matching a 64-bit required/excluded bitmask query. |
| `info <item>` | *(none)* | Display an item's region, notes, 64-bit hex bitmask, active tags, and 16-D ASCII flavor bar chart. |
| `list` | `--category cuisine\|ingredient`, `--tag TAG` | List indexed cuisines and ingredients (optionally filtered by category or tag). |
| `tags` | *(none)* | Print all 36 grouped bit flags (`Category`, `Sensory`, `Compounds`, `Dietary Allergens`) with bit position and hex mask. |

*Interactive REPL session example (`help`, `quit`/`exit` to leave; optional top-level `--db`, `--meta`, `--lib-path` flags):*

```text
$ python3 python/cli.py
VecCore Flavor Genetics CLI — Loaded 62 vectors (16D) in C11 engine.
Type 'help' for commands, 'blend sri_lankan_tamil brazilian' to try fusion search, or 'quit' to exit.

veccore> list --category cuisine
veccore> tags
veccore> blend sri_lankan_tamil brazilian --weight 0.7 --exclude CONTAINS_NUTS --top-k 5
veccore> search turmeric --metric euclidean --only ingredients --top-k 5
veccore> quit
```

### Sample Output

**1. C-Accelerated Cuisine Fusion Blend (`vec_blend` → `vec_search`):**

```text
$ python3 python/cli.py blend sri_lankan_tamil brazilian --top-k 5
Fusion Blend: 50% Sri Lankan Tamil + 50% Brazilian | metric=cosine
Dominant Axes: smoky_roasted=0.77, nutty_creamy=0.75, pungent_heat=0.72, fruity_tropical=0.70
Filters      : require=[INGREDIENT] | exclude=[NONE]
#  Slug            Name                 Category    Cosine Score  Key Tags
-  --------------  -------------------  ----------  ------------  -----------------------------------------------
1  chili_pepper    Chili Pepper         ingredient  0.8861        SPICY, SMOKY, CAPSAICIN, PYRAZINE, NIGHTSHADE
2  curry_leaf      Curry Leaf           ingredient  0.8849        AROMATIC, CITRUS, SMOKY, LIMONENE, LINALOOL ...
3  roasted_tomato  Fire-Roasted Tomato  ingredient  0.8771        SOUR, SWEET, UMAMI, SMOKY, PYRAZINE ...
4  palm_oil        Dende Red Palm Oil   ingredient  0.8744        CREAMY, SMOKY, AROMATIC, TERPENE
5  coriander_seed  Coriander Seed       ingredient  0.8725        AROMATIC, CITRUS, LINALOOL, LIMONENE, TERPENE
```

**2. Dual-Mode 64-Bit Bitmask-Filtered Similarity Search (`--require` + `--exclude`):**

```text
$ python3 python/cli.py search curry_leaf --require VEGAN,AROMATIC --exclude ALLIUM --only ingredients --top-k 5
Search: Curry Leaf (curry_leaf) | metric=cosine | require=[VEGAN, AROMATIC, INGREDIENT] | exclude=[ALLIUM]
#  Slug            Name            Category    Cosine Score  Key Tags
-  --------------  --------------  ----------  ------------  ---------------------------------------------
1  coriander_seed  Coriander Seed  ingredient  0.9267        AROMATIC, CITRUS, LINALOOL, LIMONENE, TERPENE
2  galangal        Galangal        ingredient  0.8880        SPICY, AROMATIC, CITRUS, EUGENOL, TERPENE
3  cilantro        Cilantro        ingredient  0.8683        AROMATIC, CITRUS, COOLING, LINALOOL, TERPENE
4  turmeric        Turmeric        ingredient  0.8596        BITTER, AROMATIC, CURCUMIN, TERPENE
5  ginger          Ginger          ingredient  0.8559        SPICY, AROMATIC, CITRUS, CITRAL, LIMONENE ...
```

**3. Vector & 64-Bit Bitmask Inspection:**

```text
$ python3 python/cli.py info sri_lankan_tamil
Sri Lankan Tamil (sri_lankan_tamil)  [CUISINE | South Asia]
Notes  : Dark roasted curry spices, fiery chilies, tamarind tang, fragrant curry leaf, and rich coconut milk.
Bitmask: 0x000000c2043b038d (15 flags)
Tags   : CUISINE, SPICY, SOUR, AROMATIC, CREAMY, SMOKY, CAPSAICIN, CURCUMIN, EUGENOL, LINALOOL, PIPERINE, PYRAZINE, GLUTEN_FREE, ALLIUM, NIGHTSHADE

16-D Flavor Profile:
  sweet            [######..................] 0.25
  sour             [#################.......] 0.72
  salty            [#############...........] 0.55
  bitter           [#######.................] 0.30
  umami            [############............] 0.50
  pungent_heat     [######################..] 0.92
  citrus_bright    [############............] 0.48
  floral           [######..................] 0.25
  earthy_woody     [#################.......] 0.72
  smoky_roasted    [###################.....] 0.78
  herbal_green     [################........] 0.65
  warm_spice       [######################..] 0.90
  nutty_creamy     [##################......] 0.75
  fermented_funk   [#####...................] 0.22
  fruity_tropical  [#############...........] 0.55
  cooling_minty    [##......................] 0.10
```

---

## Beyond Cuisine: Real-World Use Cases

Because `VecCore` is completely domain-agnostic (arbitrary `dim`, dense `float32`, 64-bit bitmasks, `.vbin` binary persistence), the exact same C11 engine and Python FFI drop into real production workloads:

| Use Case | Vectors (`float*`) | 64-Bit Bitmasks (`uint64_t`) | VecCore Advantage |
| :--- | :--- | :--- | :--- |
| **Local RAG & Document Search** | Sentence / chunk embeddings (`384D`–`1536D`) | Tenant ACLs, document type, language, freshness flags | Sub-millisecond pre-filtered retrieval with zero external DB daemon and millisecond `.vbin` cold starts. |
| **Recommendation Blending** | User, track, movie, or article embeddings | Explicit-content exclusions, region licensing, format flags | `vec_blend()` computes weighted midpoints between two tastes/items to surface cross-genre "bridge" recommendations. |
| **E-Commerce Filtered Search** | Product / visual catalog embeddings | In-stock, Prime/express shipping, category, dietary/allergen flags | **1.13x–2.48x faster** than single-threaded NumPy on filtered queries by skipping ~90% of float math without copying matrices. |
| **L2 Anomaly & Drift Detection** | Sensor telemetry, log, or feature embeddings | Environment, region, device-class, or severity bit flags | Fused L2 scan + deferred `sqrtf()` runs **3.55x faster** than single-threaded NumPy for nearest-centroid distance checks. |

### Runnable Multi-Domain Examples (`examples/`)

Every example runs with **zero external runtime dependencies** (pure C11 + Python stdlib) after `make shared`:

```bash
make examples                                                                  # Build & run all 3 examples
python3 examples/movie_blender.py --movie-a the_matrix --movie-b inception --require SCIFI --exclude HORROR
python3 examples/mini_rag_search.py --query "api auth token rate limit" --require PUBLIC,API --exclude DEPRECATED
```

- [`examples/basic_c_usage.c`](examples/basic_c_usage.c): Compact pure-C11 embed example (`vec_create`, `vec_add`, `vec_blend`, filtered `vec_search`, `.vbin` `vec_save`/`vec_load`, `vec_destroy`; verified under ASan + Valgrind).
- [`examples/movie_blender.py`](examples/movie_blender.py): Blends two movies in an 8-D Film-DNA space via `VecStore.blend()` + 64-bit genre/content bitmask filtering.
- [`examples/mini_rag_search.py`](examples/mini_rag_search.py): Local semantic FAQ/doc retrieval using stdlib 128-D feature-hashing embeddings + 64-bit ACL/scope filtering (`PUBLIC`/`INTERNAL`/`API`/`RUNBOOK`, excluding `DEPRECATED`) with microsecond latency reporting.

---

## API Reference

### C11 Public API (`include/veccore.h`)

| Category | Function Signature | Description |
| :--- | :--- | :--- |
| **Lifecycle** | `VecStore* vec_create(size_t capacity, size_t dim)` | Allocate contiguous store (`capacity == 0` uses default `16`). |
| | `void vec_destroy(VecStore* store)` | Free all owned buffers (`NULL`-safe). |
| **Inspection** | `size_t vec_count(const VecStore* store)` | Current vector count (`0` if `NULL`). |
| | `size_t vec_capacity(const VecStore* store)` | Allocated capacity (`0` if `NULL`). |
| | `size_t vec_dim(const VecStore* store)` | Vector dimensionality (`0` if `NULL`). |
| | `const float* vec_get_vector(const VecStore* store, size_t index)` | Read-only pointer to vector `index` (or `NULL`). |
| | `int vec_get_mask(const VecStore* store, size_t index, uint64_t* out_mask)` | Read 64-bit bitmask at `index` (`0` on success, `-1` on error). |
| **Ingestion & I/O** | `int vec_add(VecStore* store, const float* vector, uint64_t bitmask)` | Append vector + bitmask with automatic `realloc` doubling. |
| | `int vec_save(const VecStore* store, const char* path)` | Serialize store to `.vbin` v1 binary file. |
| | `VecStore* vec_load(const char* path)` | Validate header/size and load `.vbin` v1 store into RAM. |
| **Math Kernels** | `float vec_dot_product(const float* a, const float* b, size_t dim)` | 8-lane IEEE-754-safe dot product. |
| | `float vec_cosine_similarity(const float* a, const float* b, size_t dim)` | Cosine similarity clamped to `[-1.0f, 1.0f]` (`0.0f` on zero norm). |
| | `float vec_euclidean_distance(const float* a, const float* b, size_t dim)` | Non-negative L2 distance `sqrtf(sum((a - b)^2))`. |
| **Search & Blend** | `size_t vec_search(const VecStore*, const float* q, uint64_t req, uint64_t exc, MetricType, size_t top_k, SearchResult* out)` | Filtered Top-K search sorted in descending relevance (ascending ID ties). |
| | `int vec_blend(const VecStore*, uint32_t id_a, uint32_t id_b, float weight_a, float* out)` | Convex blend `weight_a * A + (1 - weight_a) * B` (`weight_a ∈ [0, 1]`). |

### Python FFI API (`python/veccore.py`)

`VecStore` (also aliased as `VectorEngine`) wraps `VecStore*` with context-manager cleanup, `Metric` (`COSINE`, `EUCLIDEAN`, `DOT`), and `SearchResult(id, score)`:

```python
from python.veccore import Metric, VecStore  # or VectorEngine

SPICY, VEGAN, NUTS = 1 << 2, 1 << 32, 1 << 34

with VecStore(dim=4) as store:
    id_a = store.add([0.9, 0.2, 0.8, 0.1], bitmask=SPICY | VEGAN)
    id_b = store.add([0.1, 0.9, 0.2, 0.8], bitmask=VEGAN | NUTS)
    store.add([0.5, 0.5, 0.5, 0.5], bitmask=SPICY | VEGAN)

    midpoint = store.blend(id_a, id_b, weight_a=0.5)
    hits = store.search(
        midpoint,
        top_k=2,
        metric=Metric.COSINE,
        required_mask=VEGAN,
        excluded_mask=NUTS,
    )
    store.save("example.vbin")
```

Methods: `add(vector, bitmask=0)`, `get_vector(index)`, `get_mask(index)`, `search(query, top_k=10, metric=Metric.COSINE, required_mask=0, excluded_mask=0)`, `blend(id_a, id_b, weight_a=0.5)`, `save(path)`, `VecStore.load(path)`, `close()`, plus read-only properties `count`, `capacity`, `dim`, `closed`, and `len(store)`.

---

## Memory Safety & Correctness Verification

All 13 C11 unit test suites (lifecycle, `realloc` growth, exact math kernels, zero-vector edge cases, 64-bit bitmask filtering, `.vbin` corruption/truncation/trailing-garbage handling, `vec_blend` `NaN`/`Inf` validation, and 14 SIMD tail dimensions from `1` to `384`) and all 29 Python FFI/CLI tests pass with zero warnings (`-Wall -Wextra -Werror`) and zero memory leaks.

**AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer:**

```text
$ ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 make asan
cc -std=c11 -Wall -Wextra -Werror -Iinclude -g -fsanitize=address,undefined -o build/test_core src/veccore.c tests/test_core.c -fsanitize=address,undefined -lm
./build/test_core
All 13 VecCore C11 unit test suites passed!
```

**Valgrind Memcheck (`make valgrind`):**

```text
$ make valgrind
valgrind --leak-check=full --show-leak-kinds=all --errors-for-leak-kinds=all --error-exitcode=1 ./build/test_core_vg
==538== Memcheck, a memory error detector
==538== Using Valgrind-3.24.0 and LibVEX; rerun with -h for copyright info
==538== Command: ./build/test_core_vg
All 13 VecCore C11 unit test suites passed!
==538== HEAP SUMMARY:
==538==     in use at exit: 0 bytes in 0 blocks
==538==   total heap usage: 217 allocs, 217 frees, 250,880 bytes allocated
==538==
==538== All heap blocks were freed -- no leaks are possible
==538== ERROR SUMMARY: 0 errors from 0 contexts (suppressed: 0 from 0)
```

**Python FFI & CLI Integration Suite (`pytest`):**

```text
$ python3 -m pytest tests/test_python.py tests/test_phase5.py -v
============================== 29 passed in 0.42s ==============================
```

---

## Repository Layout

```text
veccore/
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI (ASan, Valgrind, -O3, pytest, examples)
├── Makefile                    # Targets: shared, test, asan, valgrind, build-data, examples, bench, bench-simd, clean
├── LICENSE                     # MIT License
├── README.md                   # Project overview, benchmarks, architecture, API, verification
├── requirements-dev.txt        # Optional test/benchmark deps (pytest, numpy); runtime is zero-dep
├── docs/charts/                # High-DPI dark-mode benchmark & SIMD scaling PNG charts
├── include/
│   └── veccore.h               # Public C11 API (opaque VecStore*, VECCORE_API exports)
├── src/
│   └── veccore.c               # Arena lifecycle, .vbin I/O, 8-lane SIMD kernels, Top-K heap, vec_blend
├── python/
│   ├── veccore.py              # Zero-copy ctypes FFI wrapper (VecStore / VectorEngine)
│   └── cli.py                  # Interactive & one-shot Cuisine & Flavor Genetics CLI
├── examples/
│   ├── basic_c_usage.c         # Minimal pure-C11 embed & .vbin round-trip example
│   ├── movie_blender.py        # Multi-domain movie blending + bitmask filtering demo
│   └── mini_rag_search.py      # Zero-dep local semantic doc search with ACL bitmasks
├── scripts/
│   ├── build_flavor_db.py      # Validating JSON -> .vbin v1 + .meta.json compiler (--verify)
│   └── plot_benchmarks.py      # Matplotlib dark-mode chart generator for docs/charts/
├── benchmarks/
│   ├── bench_core.c            # Native C11 microbenchmark & -O0/-O2/-O3 SIMD scaling harness
│   └── bench_search.py         # Pure Python vs. NumPy vs. VecCore C11 FFI benchmark suite
├── data/
│   └── flavors.json            # Curated 62-item, 16-D, 36-flag Cuisine & Flavor Genetics dataset
└── tests/
    ├── test_core.c             # 13 standalone C11 unit test suites (ASan + Valgrind + -O3 verified)
    ├── test_python.py          # 21 Python ctypes FFI, NumPy zero-copy, .vbin, and blend tests
    └── test_phase5.py          # 8 dataset compiler & end-to-end CLI integration tests
```

---

## License

[MIT](LICENSE)
