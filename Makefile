ifeq ($(OS),Windows_NT)
  TARGET_OS := Windows
else
  TARGET_OS := $(shell uname -s 2>/dev/null || echo Linux)
endif

COMMON_CFLAGS := -std=c11 -Wall -Wextra -Werror -Iinclude
RELEASE_OPT   ?= -O3 -march=native -fno-math-errno
BUILD_DIR     := build
CORE_SRCS     := src/veccore.c
TEST_SRCS     := tests/test_core.c
BENCH_SRCS    := benchmarks/bench_core.c
EXAMPLE_SRCS  := examples/basic_c_usage.c

ifeq ($(TARGET_OS),Darwin)
  CC             ?= clang
  PYTHON         ?= python3
  SHARED_LIB     := libveccore.dylib
  SHARED_CFLAGS  := $(COMMON_CFLAGS) $(RELEASE_OPT) -fPIC
  SHARED_LINK    := -dynamiclib -install_name @rpath/$(SHARED_LIB)
  SHARED_LDFLAGS := -lm
  ASAN_CFLAGS    := $(COMMON_CFLAGS) -g -fsanitize=address,undefined
  ASAN_LDFLAGS   := -fsanitize=address,undefined -lm
  TEST_BIN       := $(BUILD_DIR)/test_core
  BENCH_BIN      := $(BUILD_DIR)/bench_core
  EXAMPLE_BIN    := $(BUILD_DIR)/basic_c_usage
  VEC_INFO_FLAGS := -Rpass=loop-vectorize -Rpass=slp-vectorize
else ifeq ($(TARGET_OS),Windows)
  CC             ?= gcc
  PYTHON         ?= python
  SHARED_LIB     := veccore.dll
  SHARED_CFLAGS  := $(COMMON_CFLAGS) $(RELEASE_OPT) -DVECCORE_BUILDING_DLL
  SHARED_LINK    := -shared
  SHARED_LDFLAGS := -lm
  ASAN_CFLAGS    := $(COMMON_CFLAGS) -g
  ASAN_LDFLAGS   := -lm
  TEST_BIN       := $(BUILD_DIR)/test_core.exe
  BENCH_BIN      := $(BUILD_DIR)/bench_core.exe
  EXAMPLE_BIN    := $(BUILD_DIR)/basic_c_usage.exe
  VEC_INFO_FLAGS := -fopt-info-vec-optimized
else
  CC             ?= gcc
  PYTHON         ?= python3
  SHARED_LIB     := libveccore.so
  SHARED_CFLAGS  := $(COMMON_CFLAGS) $(RELEASE_OPT) -fPIC
  SHARED_LINK    := -shared
  SHARED_LDFLAGS := -lm
  ASAN_CFLAGS    := $(COMMON_CFLAGS) -g -fsanitize=address,undefined
  ASAN_LDFLAGS   := -fsanitize=address,undefined -lm
  TEST_BIN       := $(BUILD_DIR)/test_core
  BENCH_BIN      := $(BUILD_DIR)/bench_core
  EXAMPLE_BIN    := $(BUILD_DIR)/basic_c_usage
  VEC_INFO_FLAGS := -fopt-info-vec-optimized
endif

.PHONY: all shared test asan valgrind test-portable-io test-limits test-all test-python test-python-asan build-data examples dashboard bench-c bench bench-simd clean

all: shared

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

shared: $(SHARED_LIB)

$(SHARED_LIB): $(CORE_SRCS) include/veccore.h Makefile
	$(CC) $(SHARED_CFLAGS) $(SHARED_LINK) -o $@ $(CORE_SRCS) $(SHARED_LDFLAGS)

$(TEST_BIN): $(CORE_SRCS) $(TEST_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) -o $@ $(CORE_SRCS) $(TEST_SRCS) $(ASAN_LDFLAGS)

$(BENCH_BIN): $(CORE_SRCS) $(BENCH_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(COMMON_CFLAGS) $(RELEASE_OPT) -o $@ $(CORE_SRCS) $(BENCH_SRCS) $(SHARED_LDFLAGS)

$(EXAMPLE_BIN): $(CORE_SRCS) $(EXAMPLE_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(COMMON_CFLAGS) $(RELEASE_OPT) -o $@ $(CORE_SRCS) $(EXAMPLE_SRCS) $(SHARED_LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

asan: test

# Exercise the byte-by-byte little-endian .vbin path that big-endian hosts use.
test-portable-io: $(CORE_SRCS) $(TEST_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) -DVECCORE_FORCE_PORTABLE_IO -o $(BUILD_DIR)/test_core_portable_io $(CORE_SRCS) $(TEST_SRCS) $(ASAN_LDFLAGS)
	./$(BUILD_DIR)/test_core_portable_io

# Rebuild with a tiny VECCORE_MAX_COUNT so the uint32 ID cap can be tested quickly.
test-limits: $(CORE_SRCS) $(TEST_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) -DVECCORE_MAX_COUNT=40 -DVECCORE_LIMIT_TEST -o $(BUILD_DIR)/test_core_limits $(CORE_SRCS) $(TEST_SRCS) $(ASAN_LDFLAGS)
	./$(BUILD_DIR)/test_core_limits

test-all: test test-portable-io test-limits

valgrind: $(CORE_SRCS) $(TEST_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(COMMON_CFLAGS) -g -O1 -o $(BUILD_DIR)/test_core_vg $(CORE_SRCS) $(TEST_SRCS) $(SHARED_LDFLAGS)
	valgrind --leak-check=full --show-leak-kinds=all --errors-for-leak-kinds=all --error-exitcode=1 ./$(BUILD_DIR)/test_core_vg

test-python: $(SHARED_LIB)
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

# Linux: run the Python suite against an AddressSanitizer build of the library
# (catches use-after-free from unsynchronized concurrent access, see docs/fixes/07).
test-python-asan: $(CORE_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -g -O1 -fsanitize=address -fPIC -shared -o $(BUILD_DIR)/libveccore_asan.so $(CORE_SRCS) -lm
	VECCORE_LIB_PATH=$(CURDIR)/$(BUILD_DIR)/libveccore_asan.so ASAN_OPTIONS=detect_leaks=0 \
		LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(PYTHON) -m pytest tests/test_python.py tests/test_review_fixes.py -q

build-data:
	$(PYTHON) scripts/build_flavor_db.py

examples: $(SHARED_LIB) $(EXAMPLE_BIN)
	./$(EXAMPLE_BIN)
	@echo ""
	$(PYTHON) examples/movie_blender.py
	@echo ""
	$(PYTHON) examples/mini_doc_search.py

dashboard: $(SHARED_LIB) build-data
	streamlit run dashboard/app.py

bench-c: $(BENCH_BIN)
	./$(BENCH_BIN)

bench: $(SHARED_LIB) $(BENCH_BIN)
	./$(BENCH_BIN)
	@echo ""
	$(PYTHON) benchmarks/bench_search.py

bench-simd: $(CORE_SRCS) $(BENCH_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	@echo "=== Compiler Auto-Vectorization Report ($(RELEASE_OPT)) ==="
	$(CC) $(COMMON_CFLAGS) $(RELEASE_OPT) $(VEC_INFO_FLAGS) -o $(BUILD_DIR)/bench_O3 $(CORE_SRCS) $(BENCH_SRCS) $(SHARED_LDFLAGS)
	$(CC) $(COMMON_CFLAGS) -O0 -o $(BUILD_DIR)/bench_O0 $(CORE_SRCS) $(BENCH_SRCS) $(SHARED_LDFLAGS)
	$(CC) $(COMMON_CFLAGS) -O2 -o $(BUILD_DIR)/bench_O2 $(CORE_SRCS) $(BENCH_SRCS) $(SHARED_LDFLAGS)
	@echo ""
	@echo "### SIMD & Compiler Optimization Scaling (50,000 × 64D, Top-10, Native C11)"
	@echo ""
	@echo "| Build Flags | Cosine Unfiltered | Cosine QPS | Cosine Filtered (~10%) | L2 Unfiltered | Dot Unfiltered |"
	@echo "| :--- | ---: | ---: | ---: | ---: | ---: |"
	@./$(BUILD_DIR)/bench_O0 --simd-only --label "-O0"
	@./$(BUILD_DIR)/bench_O2 --simd-only --label "-O2"
	@./$(BUILD_DIR)/bench_O3 --simd-only --label "$(RELEASE_OPT)"

clean:
	rm -rf $(BUILD_DIR) libveccore.dylib libveccore.so veccore.dll *.dSYM
