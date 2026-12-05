# Fix 06: file-size validation could be skipped; 2 GB limit on Windows

**Severity:** robustness / security-adjacent
**Files:** `src/veccore.c`, `include/veccore.h`, `tests/test_review_fixes.py`

## Problem

`vec_load` validated the exact file size before allocating, so a corrupted header claiming billions of vectors couldn't trigger a giant `malloc`. The check was wrapped in `if (fseek(fp, 0, SEEK_END) == 0) { … }`, though, so **if `fseek` failed** (on a pipe or FIFO, for example) the check was skipped entirely. The loader then went on to `vec_create(count, dim)` with whatever the header said.

Separately, it used `ftell`, which returns `long`. On Windows `long` is 32 bits, so any `.vbin` larger than 2 GB failed to load there.

## Fix

A helper determines the size with 64-bit offsets and treats every failure as a load failure:

```c
static int file_size_and_rewind_to_payload(FILE* fp, uint64_t* out_size) {
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_END) != 0) return -1;
    long long size = _ftelli64(fp);
    ...
#else
    if (fseeko(fp, 0, SEEK_END) != 0) return -1;      /* ESPIPE on pipes -> reject */
    off_t size = ftello(fp);
    ...
#endif
}
```

- `vec_load` does `goto fail` if the helper fails. Non-seekable inputs are now rejected, as documented in the header.
- POSIX builds define `_POSIX_C_SOURCE 200809L` and `_FILE_OFFSET_BITS 64` before any system header, so `fseeko`/`ftello` exist and use 64-bit `off_t` on 32-bit Linux too.
- The expected size is now computed in `uint64_t`, so a 32-bit `size_t` can't overflow the comparison.

## Tests

- **Python** `test_non_seekable_input_rejected`: creates a named pipe with `os.mkfifo`, feeds a *valid* `.vbin` into it from a thread, and checks that `VecStore.load` raises `ValueError` instead of loading without validation. It only runs where named pipes exist, which includes CI on Linux.
- All existing truncation and trailing-garbage tests still pass, in both the native and portable I/O builds.
- The Windows branch was checked by cross-compiling the library and the C test suite with MinGW-w64 (`x86_64-w64-mingw32-gcc -std=c11 -Wall -Wextra -Werror`). I couldn't execute them because there was no Windows or Wine runtime available.
