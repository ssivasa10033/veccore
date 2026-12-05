# Fix 05: `.vbin` payload was written in host byte order

**Severity:** portability bug (format contract)
**Files:** `src/veccore.c`, `include/veccore.h`, `tests/test_core.c`, `tests/test_review_fixes.py`, `Makefile`, `.github/workflows/ci.yml`

## Problem

The header was explicitly little-endian (`write_u64_le` etc.), and the docs described the format as little-endian. But the payload was a raw `fwrite(store->data, …)` / `fwrite(store->masks, …)`. On a big-endian host (s390x, some PowerPC/MIPS), the floats and masks would be written big-endian, giving files that a little-endian machine reads as garbage, and the other way round.

## Fix

Payload I/O goes through four helpers: `write_floats_le`, `write_u64s_le`, `read_floats_le`, `read_u64s_le`.

- **On little-endian hosts** (x86, ARM), they still do a single bulk `fwrite`/`fread`, because memory already matches the file format. There is no slowdown.
- **Elsewhere**, each element is converted explicitly. Writes use the float's bit pattern via `memcpy` to `uint32_t` plus `write_u32_le`, batched through a 4 KiB buffer. Reads decode in place after a bulk `fread`. No type punning, so it's strict-aliasing safe.
- Endianness is detected at runtime with a `memcpy` probe, which any compiler folds to a constant.

```c
static bool use_native_io(void) {
#ifdef VECCORE_FORCE_PORTABLE_IO
    return false;                 /* test hook: exercise the big-endian path on x86 */
#else
    const uint16_t probe = 1U; uint8_t first = 0U;
    memcpy(&first, &probe, 1U);
    return first == 1U;
#endif
}
```

The header docs now say "every field little-endian, on every host".

## Tests

- **C** `test_vbin_on_disk_is_little_endian`:
  - checks the exact bytes of `1.0f` (`00 00 80 3F`), `-2.0f`, `0.5f`, a subnormal, and two 64-bit masks
  - round-trips a 300 × 33 store (more than 4 KiB of payload, to cross chunk boundaries) byte-identically
- `make test-portable-io` builds the whole C suite with `-DVECCORE_FORCE_PORTABLE_IO`, so the byte-by-byte path big-endian hosts use is exercised on x86. Every round-trip, corruption and truncation test passes through it. CI runs this target.
- **Python** `test_file_bytes_are_little_endian` compares a saved file against bytes built independently with `struct.pack("<…")`.

## Not done

I couldn't run on real big-endian hardware. The forced-portable build is the closest substitute.
