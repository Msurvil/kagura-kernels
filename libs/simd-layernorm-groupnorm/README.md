# simd-layernorm-groupnorm

A standalone [MIT](LICENSE) C++20 library for LayerNorm, fused residual addition
and LayerNorm, and GroupNorm with optional SiLU. Kernels are single-threaded and
use no heap allocation or caller-supplied workspace. Only the C++ standard
library and compiler intrinsics are required.

## Build and test

Use CMake 3.20+ with GCC, Clang, or MSVC. These commands use a single-configuration generator.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_norm
```

With Visual Studio, add `--config Release` to the build and `-C Release` to CTest.
For ASan and UBSan on Linux with Clang or GCC, use a separate build.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSIMD_NORM_SANITIZE=ON
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j1 --output-on-failure
```

## Use

Add this directory with `add_subdirectory` and link `simd_norm::simd_norm`.
Set `BUILD_TESTING=OFF` and `SIMD_NORM_BUILD_BENCH=OFF` for a library-only build.

```cpp
#include <simd_norm/norm.hpp>

int main() {
    using namespace simd_norm;
    float x[16]{1, 2, 3, 4}, residual[16]{}, y[16]{};
    float weight[8]{1, 1, 1, 1, 1, 1, 1, 1};
    Options affine{.weight = weight, .eps = 1e-5f};

    if (layernorm(x, y, 2, 8, affine) != Status::Ok) return 1;
    if (residual_add_layernorm(x, residual, y, 2, 8, affine) != Status::Ok) return 1;
    // N=1, C=4, L=4, G=2, channels last, with SiLU.
    return groupnorm(x, y, 1, 4, 4, 2, Layout::NLC, true) == Status::Ok ? 0 : 1;
}
```

- Use dense arrays of `float`, `simd_norm::fp16`, or `simd_norm::bf16` with the
  same type for input, output, and residual. The 16-bit types convert explicitly
  to and from float, rounding to nearest with ties to even. No SIMD alignment
  is required. Output may equal input. Keep residual and output separate,
  avoid partial overlaps, and keep affine arrays disjoint from writable buffers.
- LayerNorm normalizes each of M rows of width D. The fused kernel adds each
  input to its residual once during mean accumulation and normalizes the stored,
  rounded result. GroupNorm always takes dimensions in N, C, L order. Each
  sample has G groups of C/G adjacent channels across all L positions.
- Optional FP32 weight and bias arrays have D entries for LayerNorm or C for
  GroupNorm. They default independently to one and zero. SiLU follows the
  affine transform. The AVX2 SiLU uses a range-reduced polynomial for the exponential.
- Statistics use population variance. Scalar uses FP64 Welford, and AVX2 uses
  an FP64 mean pass followed by an FP64 centered sum of squares with FMA.
  Subtraction and scaling stay in FP64 before the FP32 affine transform.
  A constant group normalizes to zero before affine even when epsilon is zero.
- Dimensions must be positive, G must divide C, and epsilon must be finite and
  nonnegative. Invalid arguments return `Status::InvalidArgument`. Callers
  supply buffers of sufficient size.

`Backend::Auto` selects `best_backend<T>()` at runtime. AVX2 requires CPU and OS
support for AVX state, AVX2 and FMA, plus F16C for FP16. Otherwise the library
uses Scalar. Set `Options::backend` to force `Backend::Scalar` or `Backend::AVX2`.
An unavailable forced backend returns `Status::UnsupportedBackend`. Configure
with `-DSIMD_NORM_ENABLE_AVX2=OFF` to build only the portable implementation.

## Measurements

Sample single-thread results on an AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64,
`-O3`, AVX2, FP32, with weight and bias. Each cell gives **µs per call / GB/s**.
D = 4096 for LayerNorm. GroupNorm uses N = M, C = 128, L = 32, G = 8.

| M | LayerNorm | Residual + LayerNorm | GroupNorm NCL | GroupNorm NLC + SiLU |
|--:|----------:|---------------------:|--------------:|---------------------:|
| 1 | 1.598 / 20.50 | 1.750 / 37.46 | 1.844 / 17.77 | 4.679 / 7.00 |
| 8 | 12.298 / 21.32 | 12.660 / 41.41 | 13.855 / 18.92 | 36.671 / 7.15 |
| 64 | 98.998 / 21.18 | 102.489 / 40.92 | 114.878 / 18.26 | 305.497 / 6.86 |

At M = 8, AVX2 LayerNorm took 14.171 µs for FP16 and 18.717 µs for BF16.
Scalar FP32 LayerNorm took 214.039 µs. Run `bench_norm` with no arguments,
`--scalar`, or `--avx2` to measure all formats and both GroupNorm layouts.

The benchmark reports the median of seven warmed batches. Logical bandwidth
counts one input read and one output write per element, plus one residual read
and write for fusion. It excludes affine parameters and internal rereads.
