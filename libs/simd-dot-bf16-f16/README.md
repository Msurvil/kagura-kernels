# simd-dot-bf16-f16

Allocation-free C++20 dot products, small-batch GEMV, Softmax, and LogSumExp with
FP32 accumulation. The static library uses only the standard library and compiler
intrinsics. [MIT license](LICENSE).

## Build and test

The project requires CMake 3.16+ and a C++20 compiler. For GCC, Clang, or MSVC
with CMake 3.20+ and a single-configuration generator such as Ninja, run
these commands in the project root.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_simd_bf16_f16
```

For a separate GCC or Clang sanitizer build on Linux, run

```sh
cmake -S . -B build-sanitize -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSIMD_DOT_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

## Use

Add the project with `add_subdirectory(simd-dot-bf16-f16)` and link
`target_link_libraries(my_app PRIVATE simd_dot::simd_dot)`.

```cpp
#include <simd_dot_bf16_f16.hpp>

int main() {
    const float weights[]{1, 2, 3, 4, 5, 6};
    const float x[]{1, 0, 1};
    std::uint16_t w[6];
    float y[2];
    simd_dot::fp32_to_bf16(weights, w, 6);
    simd_dot::gemv_bf16_fp32(w, x, y, 2, 3, 1);  // y = [4, 10]
    simd_dot::softmax_fp32_inplace(y, 2);
    return y[1] > y[0] ? 0 : 1;
}
```

- The [public header](include/simd_dot_bf16_f16.hpp) lists scalar and array
  conversions, four dot products, both GEMV formats, and FP32 normalization.
  Buffers are contiguous and need only natural element alignment. Lengths can
  include partial vectors. The two 16-bit formats use raw `std::uint16_t` storage.
- GEMV computes `Y = X Wᵀ` with row-major `W[rows, cols]`, `X[M, cols]`, and
  `Y[M, rows]`. A single decoded weight vector feeds up to eight inputs.
  Invalid batches outside 1–8 return `false` and leave output unchanged.
- The optional final `Backend` argument defaults to `Auto`. On x86,
  `resolve_backend()` checks CPUID for AVX2, FMA, F16C and verifies OS support
  for XMM/YMM state. Unsupported requests fall back to `Backend::Scalar`.
  Use `-DSIMD_DOT_ENABLE_AVX2=OFF` for a scalar-only build.
- Conversions round to nearest, ties to even, preserving signed zeros, subnormals,
  infinities, and representable NaN payloads. Signaling NaNs become quiet.
  Use the default IEEE floating-point environment. FMA and reduction order can
  change the low bits of FP32 results.
- Both normalization kernels subtract the maximum and use compensated block
  summation. LogSumExp sets aside one maximum and uses `log1p`. NaNs propagate.
  Softmax shares mass equally over tied infinite maxima. Empty Softmax does
  nothing and empty LogSumExp returns negative infinity.

## Accuracy and throughput

CTest covers all 65,536 encodings per format, midpoint rounding, unaligned tails,
every batch size, and extreme logits. The AVX2 degree-seven exponential reached
**7.90e-8 or less relative error** against double-precision `exp` across 4,866,531
sampled normal FP32 results. The sweep includes a uniform grid from −104 to 89
and neighborhoods of range-reduction boundaries. Peak absolute error for
subnormal results was 0.85 ULP.

Measured on an AMD Ryzen 7 5800X with GCC 13.3, Linux x86-64, `-O3`, AVX2,
one thread, median of nine timed samples after warmup. Each cell gives
**effective GB/s and GFLOP/s**, in that order.

| Kernel | Size | BF16 weights | FP16 weights |
|---|---|---:|---:|
| Dot with FP32 | 4,096 | 145.12 / 48.37 | 133.24 / 44.41 |
| Dot with same format | 4,096 | 65.59 / 32.80 | 126.20 / 63.10 |
| Dot with FP32 | 1,048,576 | 104.54 / 34.85 | 105.23 / 35.08 |
| Dot with same format | 1,048,576 | 65.38 / 32.69 | 106.44 / 53.22 |
| GEMV 4096 × 4096 | M = 1 | 31.93 / 31.90 | 30.17 / 30.14 |
| GEMV 4096 × 4096 | M = 4 | 13.51 / 53.85 | 13.55 / 53.99 |
| GEMV 4096 × 4096 | M = 8 | 7.19 / 57.05 | 7.19 / 57.06 |

| FP32 kernel | N = 1,024 | N = 32,768 | N = 131,072 |
|---|---:|---:|---:|
| Softmax | 13.37 / 5.02 | 12.50 / 4.69 | 13.27 / 4.98 |
| LogSumExp | 7.36 / 3.68 | 8.57 / 4.28 | 8.74 / 4.37 |

Bandwidth counts each input and output array once, including weights once per
batch. Cache reuse affects results. FMA counts as two operations. Softmax and
LogSumExp use nominal counts of `3N + 1` and `2N + 1`, excluding transcendental
functions, comparisons, and compensation. Input preparation is outside the timer.
