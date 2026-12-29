# lora-rank-adapter-simd

A zero-dependency C++20 static library for the FP32 update
`y += (alpha / rank) * B * (A * x)`. Supports ranks **4, 8, 16, 32, 64**
and FP32, IEEE FP16 or BF16 weights. Both entry points are single-threaded,
allocate no heap memory and leave ownership with the caller. [MIT license](LICENSE).

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release -j2 --output-on-failure
./build/bench_lora_simd

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLORA_SANITIZE=ON -DLORA_BUILD_BENCHMARK=OFF
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j2 --output-on-failure
```

With Visual Studio the benchmark is `build/Release/bench_lora_simd.exe`.
The combined ASan/UBSan option uses GCC or Clang. CTest checks scalar/SIMD
parity, routing, invalid inputs, allocation counts and all 16-bit encodings.
It compares against a dense FP64 `(B * A) * x` exactly for representable
test cases and with a tolerance for general inputs. FMA and reduction order
can change FP32 rounding.

## Use

Call `add_subdirectory(lora-rank-adapter-simd)` and link your target to
`lora::simd`. This example applies one adapter to rows 0 and 2.

```cpp
#include <lora_rank_adapter_simd/lora.hpp>

int main() {
    using namespace lora;
    const float a[]{1,0, 0,1, 0,0, 0,0};
    const float b[]{1,1,0,0};
    const LoraAdapterView adapters[]{
        {2, 1, 4, 2.0f, Weights::fp32(a), Weights::fp32(b)}
    };
    const std::int32_t ids[]{0, -1, 0};
    const float x[]{2,4, 6,8, 10,12};
    float y[]{1, 2, 3};
    float scratch[3 * 4];
    std::size_t grouping[3 + 1];
    const auto status = lora_apply_batched_heterogeneous(
        adapters, ids, x, y, scratch, grouping);
    return status == Status::Ok && y[0] == 4 && y[1] == 2 && y[2] == 14 ? 0 : 1;
}
```

- For one adapter across all M tokens, use
  `lora_apply_single(adapter, M, x, y, scratch)`. Provide `M * rank` scratch floats.
- Views take `in_dim, out_dim, rank, alpha, A, B`. All matrices are contiguous
  and row-major. A is `[rank, in_dim]`, B is `[out_dim, rank]`, x is
  `[M, in_dim]` and y is `[M, out_dim]`. Use the same format for A and B.
  `Weights::fp16` and `Weights::bf16` take native-endian `uint16_t` bit patterns.
- For M IDs and K adapters, provide `M * max_active_rank` scratch floats and
  `M + K` grouping indices. Each ID indexes the adapter span or is `-1` to
  skip the token. An all-skipped batch needs no workspace. Active adapters
  share input/output dimensions and can differ in rank, alpha and format.
  Grouping takes O(M + K) time. Each group reuses weights across tiles of up
  to four tokens, computing shrink and expansion together for each tile.
- Keep writable spans disjoint from each other and all inputs. Validation
  checks dimensions, ranks, finite alpha, IDs and capacities before changing y.
  Workspace contents are unspecified after a call. Check the returned `Status`.
- The optional last argument defaults to `Backend::Auto`. On x86, CPUID and
  XGETBV check AVX2, FMA, F16C and OS support for XMM/YMM state. Otherwise
  the library uses `Backend::Scalar`. Forcing unavailable `Backend::AVX2`
  returns `Status::UnsupportedBackend`. Use `-DLORA_ENABLE_AVX2=OFF` to omit SIMD.

## Benchmark

AMD Ryzen 7 5800X VM, GCC 13.3, `-O3`, AVX2/FMA, FP32, 4096 × 4096.
Times are **microseconds per batch**, median of 15 warmed samples.
The base projection uses the same token blocking as the shrink kernel.
Mixed dispatch alternates two adapters, including grouping time. M = 1
uses one active ID through that API. Percentages are adapter time divided by
separately measured base time. End-to-end overhead can vary with cache state.

| Rank | M | Base µs | Single µs | Single % | Mixed µs | Mixed % |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 2296.05 | 5.53 | 0.24 | 5.50 | 0.24 |
| 16 | 1 | 2296.05 | 9.51 | 0.41 | 9.56 | 0.42 |
| 32 | 1 | 2296.05 | 19.72 | 0.86 | 19.98 | 0.87 |
| 64 | 1 | 2296.05 | 36.04 | 1.57 | 36.42 | 1.59 |
| 8 | 4 | 3864.21 | 18.93 | 0.49 | 22.13 | 0.57 |
| 16 | 4 | 3864.21 | 23.07 | 0.60 | 26.67 | 0.69 |
| 32 | 4 | 3864.21 | 37.28 | 0.96 | 44.01 | 1.14 |
| 64 | 4 | 3864.21 | 67.47 | 1.75 | 79.81 | 2.07 |
| 8 | 8 | 6804.95 | 31.01 | 0.46 | 31.71 | 0.47 |
| 16 | 8 | 6804.95 | 45.94 | 0.68 | 45.99 | 0.68 |
| 32 | 8 | 6804.95 | 73.15 | 1.07 | 75.20 | 1.11 |
| 64 | 8 | 6804.95 | 135.32 | 1.99 | 135.78 | 2.00 |
