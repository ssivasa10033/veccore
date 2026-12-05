# Fix 08: unused `MetricFn` typedef in the public header

**Severity:** cleanup
**Files:** `include/veccore.h`, `src/veccore.c`

## Problem

`include/veccore.h` exported

```c
typedef float (*MetricFn)(const float* a, const float* b, size_t dim);
```

Nothing in the library, tests, examples or Python wrapper used it. Search used a separate, private `SearchKernelFn` with a different signature. A public type that nothing accepts or returns suggests a plug-in metric API that doesn't exist.

## Fix

- Removed `MetricFn` from the public header.
- The private `SearchKernelFn` and its per-metric wrapper functions are gone too. As part of [fix 02](02-cached-cosine-norms.md), the scan loop is specialized per metric, so the kernels are inlined rather than called through a pointer.

## Compatibility

This is a source-level removal from a public header. Any downstream code naming `MetricFn` would stop compiling. Nothing in this repository did, and no function ever took or returned the type, so nothing could have depended on it at runtime. The ABI of every exported function is unchanged.
