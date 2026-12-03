ifeq ($(OS),Windows_NT)
  TARGET_OS := Windows
else
  TARGET_OS := $(shell uname -s 2>/dev/null || echo Linux)
endif

COMMON_CFLAGS := -std=c11 -Wall -Wextra -Werror -Iinclude
BUILD_DIR     := build
CORE_SRCS     := src/veccore.c
TEST_SRCS     := tests/test_core.c

ifeq ($(TARGET_OS),Darwin)
  CC             ?= clang
  PYTHON         ?= python3
  SHARED_LIB     := libveccore.dylib
  SHARED_CFLAGS  := $(COMMON_CFLAGS) -O2 -fPIC
  SHARED_LINK    := -dynamiclib -install_name @rpath/$(SHARED_LIB)
  SHARED_LDFLAGS := -lm
  ASAN_CFLAGS    := $(COMMON_CFLAGS) -g -fsanitize=address,undefined
  ASAN_LDFLAGS   := -fsanitize=address,undefined -lm
  TEST_BIN       := $(BUILD_DIR)/test_core
else ifeq ($(TARGET_OS),Windows)
  CC             ?= gcc
  PYTHON         ?= python
  SHARED_LIB     := veccore.dll
  SHARED_CFLAGS  := $(COMMON_CFLAGS) -O2 -DVECCORE_BUILDING_DLL
  SHARED_LINK    := -shared
  SHARED_LDFLAGS := -lm
  ASAN_CFLAGS    := $(COMMON_CFLAGS) -g
  ASAN_LDFLAGS   := -lm
  TEST_BIN       := $(BUILD_DIR)/test_core.exe
else
  CC             ?= gcc
  PYTHON         ?= python3
  SHARED_LIB     := libveccore.so
  SHARED_CFLAGS  := $(COMMON_CFLAGS) -O2 -fPIC
  SHARED_LINK    := -shared
  SHARED_LDFLAGS := -lm
  ASAN_CFLAGS    := $(COMMON_CFLAGS) -g -fsanitize=address,undefined
  ASAN_LDFLAGS   := -fsanitize=address,undefined -lm
  TEST_BIN       := $(BUILD_DIR)/test_core
endif

.PHONY: all shared test asan test-python build-data clean

all: shared

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

shared: $(SHARED_LIB)

$(SHARED_LIB): $(CORE_SRCS) include/veccore.h Makefile
	$(CC) $(SHARED_CFLAGS) $(SHARED_LINK) -o $@ $(CORE_SRCS) $(SHARED_LDFLAGS)

$(TEST_BIN): $(CORE_SRCS) $(TEST_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) -o $@ $(CORE_SRCS) $(TEST_SRCS) $(ASAN_LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

asan: test

test-python: $(SHARED_LIB)
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

build-data:
	$(PYTHON) scripts/build_flavor_db.py

clean:
	rm -rf $(BUILD_DIR) libveccore.dylib libveccore.so veccore.dll *.dSYM
