CC      := clang
CFLAGS  := -std=c11 -Wall -Wextra -Werror -g -fsanitize=address,undefined -Iinclude
LDFLAGS := -fsanitize=address,undefined -lm

BUILD_DIR  := build
SHARED_LIB := libveccore.dylib
TEST_BIN   := $(BUILD_DIR)/test_core

CORE_SRCS  := src/veccore.c
TEST_SRCS  := tests/test_core.c

.PHONY: all shared test asan clean

all: shared

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

shared: $(SHARED_LIB)

$(SHARED_LIB): $(CORE_SRCS) include/veccore.h
	$(CC) $(CFLAGS) -fPIC -dynamiclib -install_name @rpath/$(SHARED_LIB) -o $@ $(CORE_SRCS) $(LDFLAGS)

$(TEST_BIN): $(CORE_SRCS) $(TEST_SRCS) include/veccore.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CORE_SRCS) $(TEST_SRCS) $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

asan: test

clean:
	rm -rf $(BUILD_DIR) $(SHARED_LIB) *.dSYM
