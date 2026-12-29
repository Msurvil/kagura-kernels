# vnni-mxfp4-q8act-reuse-cache

A standalone MIT-licensed C++20 library for CPU mixture-of-experts layers. Quantize
`M = 1..8` activation rows once into caller-owned Q8 blocks, then share a read-only
view across MXFP4 experts. Quantization, routing and expert evaluation allocate
no heap memory. The library has no external dependencies.

## Use

Link the CMake target `mxfp4::q8` after `add_subdirectory`. This example runs two
experts on two tokens of width 33, with three output rows per expert.

```cpp
#include <mxfp4/q8_cache.hpp>

bool run(std::span<const float> input,
         std::span<const mxfp4::BlockMXFP4> expert_a,
         std::span<const mxfp4::BlockMXFP4> expert_b,
         std::span<float> out_a, std::span<float> out_b) {
    std::array<mxfp4::BlockQ8_32, 4> storage;
    const auto cache = mxfp4::quantize_once(input, 2, 33, storage);
    return cache && cache.apply_expert(expert_a, 3, out_a)
                 && cache.apply_expert(expert_b, 3, out_b);
}
```

- Reserve `required_blocks(M, K) = M * ceil(K / 32)` blocks, 40 bytes each.
  Use positive `K`. A final partial block is zero-padded. The optional arguments
  after storage select a backend and input row stride in floats (zero means `K`).
- Weights have shape `[rows][ceil(K / 32)]`, outputs `[M][rows]`, both contiguous.
  Use `cache.subbatch(first, count)` for a contiguous range or `cache.subbatch(i)`
  for one routed token. `cache.token(i)` exposes its blocks to custom kernels.
- The float input can be released immediately. Keep storage alive and unchanged
  until all readers finish. Concurrent readers need separate outputs. All writable
  buffers must be disjoint from inputs.
- Invalid shapes, short spans or unavailable requested backends yield an empty
  view or `false` before writing. Each call to `quantize_once` starts a new batch.

## Numerical contract

Each `BlockQ8_32` holds an FP32 scale, the int32 sum of 32 signed codes, and the
codes themselves. Nonfinite inputs become zero. A zero block has zero scale and
codes. Otherwise the scale is `max(absmax / 127, denorm_min)`. Divide in FP32,
round to nearest with ties to even, then clamp to `[-127, 127]`. Use the default
IEEE rounding mode, gradual underflow and no fast-math.

Each 17-byte `BlockMXFP4` starts with E8M0 (`2^(e-127)`, 255 means NaN). Byte
`qs[i]` packs E2M1 lanes `i` low and `i+16` high. The sign bit negates magnitudes
`0, 0.5, 1, 1.5, 2, 3, 4, 6`. SIMD computes an unsigned-by-signed dot using
`2 * E2M1 + 12`, then subtracts `12 * sum`. Each corrected block is scaled in
FP64, rounded to FP32 and accumulated in block order. Parity means bitwise
agreement with fresh Q8 quantization and the scalar calculation.

## Build and test

Use CMake 3.21+ and a C++20 compiler with AVX-VNNI intrinsics on x86-64
(GCC 13, Clang 18 or MSVC 19.44). The commands use this workspace's host
semaphore. Omit the `oss-build-slot` prefix on machines without that wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/reuse_bench
```

For ASan/UBSan configure a separate GCC or Clang Debug build with
`-DMXFP4_SANITIZE=ON`. The 12 tests cover dispatch, invalid spans, rounding,
extremes, tails, quantization parity, all packed codes and exponents, dot parity,
reuse, routing, concurrent reads and zero allocations.

`best_backend()` checks CPUID and OS XMM/YMM state. AVX2 + FMA enables vector
quantization and dot products. AVX-VNNI (CPUID 7.1 EAX bit 4) selects VEX
`vpdpbusd` for the dot. SIMD files have separate compiler flags. Other CPUs
use scalar code. Set `-DMXFP4_ENABLE_SIMD=OFF` to build scalar-only.

## Measured reuse

AMD Ryzen 7 5800X guest, Linux x86-64, GCC 13.3 Release, AVX2, one pinned
thread, `K = 4096`. Times are microseconds per batch, medians of 11 samples
with alternating order. Both paths include quantization and all expert rows.
The benchmark uses preallocated buffers, checks block counts and compares every
output byte. Pass `scalar`, `avx2` or `avx-vnni` to request a specific backend.

| Tokens | Experts | Rows/expert | Blocks before → after | Re-quantize (µs) | Reuse (µs) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 1024 → 128 | 9.09 | 3.04 | 2.99× |
| 1 | 8 | 16 | 1024 → 128 | 41.16 | 35.25 | 1.17× |
| 1 | 8 | 128 | 1024 → 128 | 281.88 | 275.31 | 1.02× |
| 4 | 1 | 16 | 512 → 512 | 16.26 | 16.25 | 1.00× |
| 4 | 4 | 16 | 2048 → 512 | 65.22 | 55.12 | 1.18× |
| 4 | 8 | 1 | 4096 → 512 | 33.52 | 9.87 | 3.40× |
| 4 | 8 | 16 | 4096 → 512 | 131.62 | 108.23 | 1.22× |
| 4 | 8 | 128 | 4096 → 512 | 858.89 | 836.84 | 1.03× |
| 8 | 8 | 1 | 8192 → 1024 | 66.51 | 19.04 | 3.49× |
| 8 | 8 | 16 | 8192 → 1024 | 249.50 | 202.36 | 1.23× |
| 8 | 8 | 128 | 8192 → 1024 | 1604.93 | 1558.62 | 1.03× |

Eight experts eliminate seven of eight quantization passes. The time saved is
a smaller fraction of total latency as the number of output rows grows.
