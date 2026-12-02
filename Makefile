CC             := clang
PYTHON         ?= python3

COMMON_CFLAGS  := -std=c11 -Wall -Wextra -Werror -Iinclude
SHARED_CFLAGS  := $(COMMON_CFLAGS) -O2 -fPIC
SHARED_LDFLAGS := -lm
ASAN_CFLAGS    := $(COMMON_CFLAGS) -g -fsanitize=address,undefined
ASAN_LDFLAGS   := -fsanitize=address,undefined -lm

BUILD_DIR  := build
SHARED_LIB := libveccore.dylib
TEST_BIN   := $(BUILD_DIR)/test_core

CORE_SRCS  := src/veccore.c
TEST_SRCS  := tests/test_core.c

.PHONY: all shared test asan test-python clean

all: shared

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

shared: $(SHARED_LIB)

$(SHARED_LIB): $(CORE_SRCS) include/veccore.h Makefile
	$(CC) $(SHARED_CFLAGS) -dynamiclib -install_name @rpath/$(SHARED_LIB) -o $@ $(CORE_SRCS) $(SHARED_LDFLAGS)

$(TEST_BIN): $(CORE_SRCS) $(TEST_SRCS) include/veccore.h Makefile | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) -o $@ $(CORE_SRCS) $(TEST_SRCS) $(ASAN_LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

asan: test

test-python: $(SHARED_LIB)
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

clean:
	rm -rf $(BUILD_DIR) $(SHARED_LIB) *.dSYM
