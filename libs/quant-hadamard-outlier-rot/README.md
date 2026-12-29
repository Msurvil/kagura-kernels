# quant-hadamard-outlier-rot

A dependency-free C++20 library for spreading channel outliers before low-bit
quantization. It applies a normalized Fast Walsh-Hadamard Transform (FWHT)
in place to FP32 or FP64 rows. MIT licensed.

## Use

Link the CMake target `qhr::qhr` and include `<qhr/hadamard.hpp>`.

```cpp
#include <qhr/hadamard.hpp>

void rotate(std::span<float> activation, std::span<float> weight) {
    static const qhr::Plan<float> plan(5120, 128, 42);
    plan.forward(activation);
    plan.forward(weight);
    // Quantize both rows here.
}
```

Applying the same orthogonal rotation to activation and weight rows preserves
their dot product before quantization. Call `plan.inverse(row)` to undo the
rotation. Quantization loss remains. For row vectors, forward computes
`x D H` and inverse computes `x H D`. Each block of `H` is the natural-order
Sylvester matrix scaled by `1/sqrt(block_size)`. A seed generates one SplitMix64
word per channel in row order. A set high bit gives −1, otherwise +1. The
sequence continues across blocks and repeats on each call.

- `Plan<double>(1024)` uses a single block without signs. Seed zero enables signs.
- `Plan<float>(2304, 128, 42)` uses 18 independent blocks. The 5120 example uses 40.
  A zero or omitted block size selects the full row. The block size must be a
  power of two dividing the nonzero dimension. Invalid shapes and mismatched
  row lengths throw `std::invalid_argument` before modifying the row.
- Reuse the plan on distinct rows, including concurrently. Only seeded plans
  allocate sign storage. Valid calls need no heap allocation or SIMD alignment.
  Work per row is proportional to the dimension times the number of stages.
- The fourth argument defaults to `qhr::Backend::automatic`. On x86-64 it selects
  AVX2/FMA when available. Force `scalar` for the reference or `avx2` to require
  support (throws `std::runtime_error` if unavailable). Blocks shorter than one
  vector use scalar arithmetic. Use `-DQHR_ENABLE_AVX2=OFF` for a scalar build.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands show the local build-slot
wrapper. Omit `oss-build-slot` on machines without it.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/hadamard_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQHR_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

With MSVC use an x64 generator, add `--config Release` to the build and
`-C Release` to CTest. The sanitizer option requires GCC or Clang.

The eight tests check a dense matrix oracle, norm and dot-product preservation,
fixed signs, block isolation, bitwise scalar/SIMD parity, bounds, outlier
suppression and allocation counts. Exact equality holds for the tested integer
rows with power-of-four blocks. General floating-point inputs incur rounding.
On the seeded random test rows the largest FP32/FP64 round-trip L2 errors were
4.94e−6 and 8.18e−15, with relative norm drift at most 4.26e−8 and 1.78e−15.
The largest FP32 outlier round-trip error was 9.802e−6. Normalization is
last, so inputs must leave headroom for intermediate sums.

## Measured FP32 forward performance

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread pinned to CPU 2.
Each time is the median of nine trials on a warm row, with plan construction
excluded. Each trial chains `floor(2^23 / D)` forward calls. Effective GB/s
counts one row read and one write (8 × D bytes) per call.

| D | Block | Scalar ns/row | GB/s | AVX2 ns/row | GB/s | Speedup | Crest before → after | Reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 159.92 | 3.20 | 20.93 | 24.47 | 7.64× | 7.97 → 1.17 | 6.84× |
| 128 | 128 | 356.64 | 2.87 | 34.28 | 29.87 | 10.40× | 11.24 → 1.24 | 9.05× |
| 256 | 256 | 774.05 | 2.65 | 72.66 | 28.19 | 10.65× | 15.80 → 1.43 | 11.03× |
| 1024 | 1024 | 3561.71 | 2.30 | 480.22 | 17.06 | 7.42× | 30.48 → 1.91 | 15.92× |
| 4096 | 4096 | 16026.30 | 2.04 | 2459.17 | 13.32 | 6.52× | 53.91 → 2.74 | 19.69× |
| 5120 | 128 | 14081.87 | 2.91 | 1308.90 | 31.29 | 10.76× | 58.19 → 6.84 | 8.51× |

Crest is max absolute value divided by RMS. The benchmark measures it after
one rotation of a fixed ±1 row with a single +100 channel. At D = 4096,
Pearson kurtosis fell from 2060.76 to 2.01. At D = 5120 it fell from 2239.06
to 19.20 because the spike spreads only within its 128-channel block.
