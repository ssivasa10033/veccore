# VecCore

[![CI](https://github.com/ssivasa10033/veccore/actions/workflows/ci.yml/badge.svg)](https://github.com/ssivasa10033/veccore/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

VecCore is a small, dependency-free C11 library for **exact (brute-force) nearest-neighbour search** over in-memory `float32` vectors, with a `ctypes` Python wrapper. Each vector carries a 64-bit tag mask, and queries can require or exclude tags before any floating-point work is done.

On one core it's **1.3–1.6x faster than well-tuned NumPy on tag-filtered queries** at 50k vectors, because it tests the mask and scores in one pass instead of copying matching rows out. On unfiltered queries NumPy's BLAS matrix-vector product is faster: about even at 1k vectors, 1.05–1.4x faster than VecCore at 50k. Against pure Python it's roughly 120–460x faster at 50k.

<img width="1668" height="804" alt="image" src="https://github.com/user-attachments/assets/04caa2c2-2f58-45d3-9252-63bc8f69d023" />

## What it is, and what it isn't

| It is | It isn't |
| :--- | :--- |
| Exact top-K search: cosine, L2, dot product | An approximate index (no HNSW / IVF / PQ). Every query scans every vector: O(N·D). |
| One store, IDs `0..N-1` in insertion order | A database: no delete, no external IDs, no transactions |
| Up to 2³² − 1 vectors (IDs are `uint32_t`), 64 tags per vector | Distributed or persistent beyond a single `.vbin` file |
| Single-threaded C; parallel scans via `search(..., num_threads=N)` in Python or `vec_search_range()` in C | Internally synchronized in C (the Python wrapper adds a reader/writer lock) |

Brute force is a good fit up to roughly a few million vectors: 1M × 64D takes about 14 ms per query on one thread and 10 ms on two. More threads barely help (9.1 ms on four) because each query streams 256 MB, ~28 GB/s, which is near the machine's memory bandwidth. Past that point you want an approximate index.

## How it works

- **Storage.** Vectors live in one contiguous `float*` buffer (`data[i * dim + j]`). Alongside it are a `uint64_t*` mask array and a `float*` array of cached L2 norms. Buffers grow by doubling, with overflow-checked `realloc`; `vec_add_batch` grows them at most once per batch.
- **Search.** For each vector, the mask test `(m & req) == req && (m & exc) == 0` runs first. Survivors are scored by an 8-lane kernel that GCC/Clang auto-vectorize without `-ffast-math`. Cosine uses the cached norm, so it is a single dot-product pass. L2 compares squared distances and only takes `sqrtf` of the final K. Each metric has its own specialised loop, so there is no indirect call per candidate. Winners are kept in a fixed-size heap inside the caller's output buffer, so a query makes no allocations, then heapsorted. Ties are broken by ascending ID.
- **Numeric safety.** NaN and ±Inf are rejected on insert, update, load and query. Huge finite inputs can still overflow to NaN inside a kernel; such scores always rank last.
- **Persistence.** `.vbin` is a 24-byte little-endian header (`"VCOR"`, version, dim, count) followed by little-endian `float32` data and `uint64` masks. The format is identical on every host, and big-endian machines convert explicitly. The loader checks the exact file size before allocating and rejects truncated, oversized, non-finite or non-seekable input.
- **Blend.** `vec_blend` returns `w·A + (1−w)·B`. Searching with that vector finds items between two others.

## Benchmarks

Machine: AMD Ryzen 9 5900X (AVX2/FMA), GCC 14.2.0 `-O3 -march=native -fno-math-errno`, Docker/WSL2 (Linux 6.18.58), Python 3.11.18, NumPy 2.4.6 pinned to 1 BLAS thread. 64-D random vectors, top-10. Each cell is the **median of 3 runs × 150 queries** (with QPS and ratios recomputed from the medians). Numbers on your machine will differ, so re-run them (see below).

The NumPy baseline is the fastest reasonable single-threaded version. Norms and squared norms are cached outside the timed region. Cosine and L2 are one matrix-vector product each, with L2 re-scored exactly on a shortlist. Filtered queries are timed both as gather-then-score and score-then-mask, and the faster is reported. All engines are checked for identical top-K IDs and scores before timing. In the tables below, **>1.00x vs. NumPy means VecCore is faster**.

![Benchmark comparison](docs/charts/benchmark_comparison.png)

**Cosine top-10 by dataset size** (ms, VecCore through the Python FFI):

| Vectors | Pure Python | NumPy (best) | VecCore | VecCore vs. NumPy |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 unfiltered | 3.78 | 0.023 | 0.022 | 1.08x |
| 10,000 unfiltered | 37.7 | 0.074 | 0.094 | 0.79x |
| 50,000 unfiltered | 189 | 0.298 | 0.420 | 0.71x |
| 1,000 filtered (~10%) | 0.50 | 0.027 | 0.014 | 1.89x |
| 10,000 filtered (~10%) | 4.14 | 0.056 | 0.034 | 1.64x |
| 50,000 filtered (~10%) | 23.1 | 0.189 | 0.141 | 1.34x |

**All metrics at 50,000 × 64D** (ms):

| Metric | Mode | Pure Python | NumPy (best) | VecCore | vs. NumPy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Cosine | Unfiltered | 189 | 0.297 | 0.417 | 0.71x |
| Cosine | Filtered (~10%) | 23.7 | 0.189 | 0.141 | 1.34x |
| Euclidean | Unfiltered | 159 | 0.320 | 0.346 | 0.92x |
| Euclidean | Filtered (~10%) | 21.2 | 0.210 | 0.129 | 1.62x |
| Dot | Unfiltered | 115 | 0.295 | 0.311 | 0.95x |
| Dot | Filtered (~10%) | 15.6 | 0.191 | 0.128 | 1.50x |

**Reading the numbers honestly** (`>1.00x` means VecCore is faster):

- **Unfiltered, NumPy leads at 10k–50k** (VecCore runs at 0.71x cosine, 0.92x L2, 0.95x dot at 50k) because NumPy's BLAS matrix-vector kernel (hand-written assembly in OpenBLAS) is faster on AVX2 than VecCore's auto-vectorized loop. At 1k vectors it's roughly a tie (1.08x; Python→C call overhead is ~6.7 µs on a 1-vector store).
- **Filtered, VecCore leads (1.34–1.62x at 50k)** because it tests the mask and scores in one pass over the data. NumPy has to either copy the matching rows (`matrix[ids]`) or score every row and throw most results away.
- **The old README's "3.55x faster than NumPy on L2"** came from a NumPy baseline that built a full N×D difference matrix on every query. Against the cached-norm baseline above, NumPy is slightly faster unfiltered (VecCore 0.92x) and VecCore leads filtered (1.62x). See [docs/fixes/03](docs/fixes/03-fair-numpy-baselines.md).

![SIMD scaling](docs/charts/simd_scaling.png)

| Native C, 50k × 64D | Cosine | Cosine filtered | L2 | Dot |
| :--- | ---: | ---: | ---: | ---: |
| `-O0` | 7.49 ms | 0.792 ms | 7.73 ms | 7.27 ms |
| `-O2` | 0.424 ms | 0.129 ms | 0.387 ms | 0.338 ms |
| `-O3 -march=native -fno-math-errno` | 0.388 ms | 0.126 ms | 0.325 ms | 0.278 ms |

Reproduce: `make bench` (native C + Python/NumPy tables), `make bench-simd`, and `python3 benchmarks/bench_search.py --json out.json && python3 scripts/plot_benchmarks.py --json out.json --env-label "your machine"`.

## Quickstart

```bash
make shared                                   # libveccore.so / .dylib / veccore.dll
python3 scripts/build_flavor_db.py --verify   # build the demo dataset
python3 python/cli.py                         # interactive demo
```

```python
import numpy as np
from python.veccore import Metric, VecStore

VEGAN, NUTS = 1 << 32, 1 << 34

with VecStore(dim=4) as store:
    ids = store.add_batch(
        np.array([[0.9, 0.2, 0.8, 0.1], [0.1, 0.9, 0.2, 0.8], [0.5, 0.5, 0.5, 0.5]], dtype=np.float32),
        bitmasks=[VEGAN, VEGAN | NUTS, VEGAN],
    )
    midpoint = store.blend(ids[0], ids[1], weight_a=0.5)
    hits = store.search(midpoint, top_k=2, metric=Metric.COSINE,
                        required_mask=VEGAN, excluded_mask=NUTS)
    store.update(ids[2], [0.4, 0.6, 0.4, 0.6], bitmask=VEGAN)
    store.save("example.vbin")
```

The Python wrapper has no runtime dependencies. NumPy arrays are passed to C without copying when they are already C-contiguous `float32`.

## API

### Python (`python/veccore.py`)

| Method | Notes |
| :--- | :--- |
| `VecStore(dim, capacity=0)`, `VecStore.load(path)` | Context manager; `close()` is idempotent |
| `add(vector, bitmask=0) -> int` | Raises `ValueError` on NaN/Inf or wrong length |
| `add_batch(vectors, bitmasks=None) -> range` | One C call; all-or-nothing. ~25x faster than looping `add()` (200k × 64: 39 ms vs 0.98 s) |
| `update(index, vector, bitmask=0)` | In place; IDs stay stable |
| `search(query, top_k=10, metric=COSINE, required_mask=0, excluded_mask=0, *, num_threads=1)` | `num_threads > 1` splits the scan into ID ranges and merges; results are identical. Pays off from roughly 100k+ vectors |
| `blend(id_a, id_b, weight_a=0.5)`, `get_vector(i)`, `get_mask(i)`, `save(path)` | |
| `count`, `capacity`, `dim`, `closed`, `len(store)` | |

**Thread safety:** every method may be called from any thread. Reads (search, blend, get, save) run concurrently. `add`/`add_batch`/`update`/`close` wait for in-flight reads and run exclusively.

### C (`include/veccore.h`)

| Function | Notes |
| :--- | :--- |
| `vec_create`, `vec_destroy` | |
| `vec_add`, `vec_add_batch`, `vec_update` | Return `-1` on NaN/Inf, full store, or OOM; the store is unchanged on failure |
| `vec_search`, `vec_search_range` | `_range` scans `[begin, end)`, for caller-managed threading |
| `vec_save`, `vec_load` | `.vbin` v1, little-endian on every host |
| `vec_blend`, `vec_dot_product`, `vec_cosine_similarity`, `vec_euclidean_distance` | |
| `vec_count`, `vec_capacity`, `vec_dim`, `vec_get_vector`, `vec_get_mask` | |

A `VecStore` has no internal locking. Concurrent read-only calls are safe. `vec_add*`, `vec_update` and `vec_destroy` must not overlap with any other call on the same store (the full contract is in the header).

## Demo: cuisine flavor profiles

`data/flavors.json` holds 62 cuisines and ingredients, each scored by hand on 16 sensory axes (sweet, umami, pungent heat, …) and tagged with up to 36 flags (dietary, allergen, aroma-compound). Because the vectors are hand-labelled, results reflect those labels rather than measured data. The dataset is a demo of filtering and blending, not a flavor model.

```text
$ python3 python/cli.py search curry_leaf --require VEGAN,AROMATIC --exclude ALLIUM --only ingredients --top-k 5
Search: Curry Leaf (curry_leaf) | metric=cosine | require=[VEGAN, AROMATIC, INGREDIENT] | exclude=[ALLIUM]
#  Slug            Name            Category    Cosine Score  Key Tags
1  coriander_seed  Coriander Seed  ingredient  0.9267        AROMATIC, CITRUS, LINALOOL, LIMONENE, TERPENE
2  galangal        Galangal        ingredient  0.8880        SPICY, AROMATIC, CITRUS, EUGENOL, TERPENE
3  cilantro        Cilantro        ingredient  0.8683        AROMATIC, CITRUS, COOLING, LINALOOL, TERPENE
...
```

CLI commands: `search`, `blend`, `filter`, `info`, `list`, `tags` (run `help` in the REPL for flags).

### Interactive dashboard (optional)

`dashboard/app.py` provides an optional Streamlit + Plotly UI over the same live C11 `VecStore` (`dashboard/requirements.txt` keeps its dependencies separate from core VecCore): live flavor blending and tag-mask inspection, a pure-NumPy 2D PCA view, and index/benchmark telemetry.

```bash
# Via Docker (opens http://localhost:8501)
docker build -f Dockerfile.dashboard -t veccore-dashboard .
docker run --rm -p 8501:8501 veccore-dashboard

# Or locally (Linux / macOS / MSYS2 with a C compiler)
pip install -r dashboard/requirements.txt
make dashboard
```

Other examples (run them all with `make examples`):

- `examples/basic_c_usage.c` shows the C API end to end.
- `examples/movie_blender.py` blends two films in a hand-made 8-D space with genre filters.
- `examples/mini_doc_search.py` is document retrieval with ACL-style tag filters. Its embeddings are hashed character trigrams, so matching is lexical rather than semantic. It is the retrieval half of a RAG pipeline, with no generation step.

## Testing

```bash
make asan               # 20 C test suites under ASan + UBSan
make test-portable-io   # same suites through the byte-by-byte big-endian .vbin path
make test-limits        # rebuilds with VECCORE_MAX_COUNT=40 to test the uint32 ID cap
make valgrind           # C suites under Valgrind Memcheck
python3 -m pytest tests # 47 Python tests (FFI, CLI, regression tests for docs/fixes, dashboard engine)
make test-python-asan   # Python suite against an ASan build of the library (Linux)
```

CI runs all of the above plus an `-O3 -march=native` test build and the examples.

## Repository layout

```text
include/veccore.h        public C API
src/veccore.c            storage, .vbin I/O, kernels, top-K search
python/veccore.py        ctypes wrapper (VecStore)
python/cli.py            flavor-profile demo CLI
dashboard/               optional Streamlit + Plotly UI (`app.py`, `engine.py`, `requirements.txt`)
Dockerfile.dashboard     container build for the optional dashboard
.streamlit/              dark-mode theme config for the dashboard
examples/                C usage, movie blending, document search
benchmarks/              native C and Python/NumPy benchmark harnesses
scripts/                 dataset compiler, chart generator
tests/                   C suites, Python FFI/CLI/dashboard tests, regression tests
docs/fixes/              write-ups of the review fixes
docs/charts/             benchmark charts
```

## Changelog

The fixes from the December 2026 code review are documented one per file in [`docs/fixes/`](docs/fixes/).

## License

[MIT](LICENSE)
