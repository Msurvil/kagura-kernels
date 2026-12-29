# quant-mxfp8-e4m3-avx2

Standalone C++20 Block-32 MXFP8 codec with an FP64 scalar reference and AVX2
encode, decode and fused dot products. The library has no dependencies beyond
the standard library and uses caller-owned storage. MIT licensed.

## Use

Add the directory with CMake and link `mxfp8::mxfp8`. Only the vector kernel
translation unit needs AVX2 and FMA compiler flags. Call the `avx2` functions
on CPUs with both features. There is no runtime dispatch.

```cpp
#include <mxfp8/mxfp8.hpp>

int main() {
    std::array<float, 64> weights{1.0f, -0.5f, 0.25f};
    std::array<mxfp8::Block, 2> blocks;
    std::array<float, 64> restored;
    if (!mxfp8::avx2::encode(weights, blocks) ||
        !mxfp8::avx2::decode(blocks, restored)) {
        return 1;
    }
    auto result = mxfp8::avx2::dot(blocks, weights);
    return result == 1.3125f ? 0 : 1;
}
```

Bulk operations take disjoint spans with exactly 32 floats per block. Invalid
lengths return `false` before writing or `std::nullopt` for dot products.
Empty spans are valid. No SIMD alignment is required. `encode_block` also
accepts a fixed scale byte. Both `scalar` and `avx2` support dot products
against FP32 or another block span without allocating a decoded array.
AVX2 uses four FP32 FMA accumulators. The reference multiplies and sums
decoded FP32 values in FP64, so reduction order and precision can affect
the result.

## Representation

Each 33-byte `Block` contains 32 E4M3 codes in input order followed by one
E8M0 scale byte. For sign bit `s`, exponent `e` and fraction `m`, apply
`(-1)^s * 2^(scale-127)` to the following magnitude.

| E4M3 fields | Magnitude |
| --- | --- |
| e = 0 | m × 2⁻⁹, including signed zero |
| e = 1…15 | (1 + m/8) × 2^(e−7), up to 448 |
| e = 15, m = 7 | Signed quiet NaN |

The encoder selects the smallest scale in 0…254 that covers the largest
finite magnitude. All-zero blocks and blocks without a nonzero finite value
use 127. Scale 0 means 2⁻¹²⁷. Scale 255 produces positive quiet NaNs.
Rounding is nearest with ties to even, including at the normal/subnormal
boundary. Overflow and infinities saturate to signed 448 at the selected
scale. NaNs retain their sign. FP32 decode saturates finite out-of-range
values at the signed FP32 limit. `scalar::decode_value_f64` preserves the
full scaled value. Conversion preserves FP32 subnormals even with FTZ/DAZ.

## Build and verify

Use CMake 3.20+ with GCC or Clang on Linux, or MSVC 19.44 on Windows x64.
For multi-configuration generators add `--config Release` to the build
and `-C Release` to CTest. The sanitizer option uses GCC or Clang on Linux.
In this workspace, prefix build and test commands with `oss-build-slot`.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel -j1 --output-on-failure
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMXFP8_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

The eight tests cover all 65,536 code and scale pairs, representable rounding
midpoints and both neighboring FP32 values, scale selection, seeded parity,
dot products, buffer boundaries, allocation counts and quantization quality.

## Weight reconstruction

**Both requested targets, SQNR > 35 dB and cosine ≥ 0.9999, are outside
the precision of E4M3 on these matrices.** Each test uses 512 × 512 FP32
weights, seed 20261229, and FP64 sums over the entire matrix. SQNR is
`10 log10(sum(x²) / sum((x-y)²))`. Cosine is `dot(x,y) / (||x|| ||y||)`.

| Distribution | SQNR (dB) | Cosine | SQNR ceiling (dB) | Cosine upper bound |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 31.504217 | 0.999646319 | 31.504217 | 0.999827895 |
| Student-t, 3 degrees of freedom | 31.330544 | 0.999632805 | 31.330544 | 0.999839535 |

Even with unrestricted exponents, every nonzero E4M3 magnitude has the
form `n × 2^k` for integer `n` from 8 to 15. Power-of-two scaling only
changes `k`. Independent nearest rounding on this larger set gives a lower
bound on squared error. For cosine, the test also allows a global gain and
bounds the error between sampled gains. See `tests/test_quality.cpp`.

CTest checks that squared error stays within 0.01% of that independent
minimum. Run `build-rel/test_quality --require-targets` to enforce the
requested thresholds directly. It prints both results and exits with failure
on these inputs.

## Benchmark

Run `build-rel/mxfp8_avx2_bench` for a 5120 × 2304 weight matrix or add
`--blocks` for 5120 × 2304 blocks (377,487,360 values). The first case
reports medians of five trials. The second totals 32 distinct tiles of
160 × 2304 blocks. Both discard one warm-up, alternate implementation
order and check encoded bytes and decoded bits outside the timed regions.
Inputs are uniform in [−1, 1) with seed 12345. Decimal GB/s counts four
FP32 bytes per value. Latencies are amortized per block. Scalar encode
uses a binary search over exact FP64 midpoints.

Measured on Linux with an AMD Ryzen 7 5800X, single thread, GCC 13.3 Release.

| 5120 × 2304 workload | Kernel | Scalar GB/s | AVX2 GB/s | Speedup | Scalar ns/block | AVX2 ns/block |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Values | Encode | 0.148 | 6.620 | 44.58× | 861.98 | 19.34 |
| Values | Decode | 3.165 | 15.179 | 4.80× | 40.44 | 8.43 |
| Blocks | Encode | 0.147 | 6.534 | 44.56× | 873.05 | 19.59 |
| Blocks | Decode | 3.112 | 15.259 | 4.90× | 41.13 | 8.39 |
