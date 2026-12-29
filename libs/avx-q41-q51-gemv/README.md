# avx-q41-q51-gemv

A standalone MIT-licensed C++20 static library for single-threaded GEMV and
small-batch GEMM. It computes row-major `Y[M,N] = X[M,K] * W[N,K]^T` for
`1 <= M <= 16`, positive `N`, and positive `K` divisible by 32. All buffers
belong to the caller. The library has no external dependencies or heap allocations.

## Build and check

Use CMake 3.20+ with GCC, Clang, or MSVC. For a multi-configuration generator
add `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_q41_q51

# GCC or Clang
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQGEMV_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

Link `qgemv::qgemv` via CMake. To build just the library, set
`-DBUILD_TESTING=OFF -DQGEMV_BUILD_BENCH=OFF`. The baseline dispatcher checks
CPUID and OS support for YMM state once. It selects AVX-VNNI, AVX2, or scalar
in that order. The SIMD kernels require AVX2, FMA and F16C. CMake probes
compiler support and applies ISA flags only to the kernel sources.
`-DQGEMV_ENABLE_SIMD=OFF` forces a portable scalar build.

## Usage

```cpp
#include <avx_q41_q51_gemv.hpp>

int main() {
    using namespace qgemv;
    constexpr std::size_t M = 4, N = 3, K = 64;
    float weights[N * K]{}, input[M * K]{}, output[M * N]{};
    weights[0] = 2.0f;
    input[0] = 3.0f;

    BlockQ4_1 w[N * (K / QK)];
    BlockQ8_1 scratch[M * (K / QK)];
    if (!quantize_q4_1(weights, w, N * K)) return 1;   // Once per weight matrix
    if (!quantize_q8_1(input, scratch, M * K)) return 1;
    if (!gemm(w, scratch, output, N, K, M)) return 1;
    return output[0] > 5.99f && output[0] < 6.01f ? 0 : 1;
}
```

For Q5 use `BlockQ5_1` and `quantize_q5_1`. For one input row call
`gemv(w, scratch, output, N, K)`. Quantizers and `dequantize(blocks, floats, count)`
take a count of scalar elements and default to one block. Use disjoint,
contiguous, naturally aligned buffers, finite inputs, weights in the finite
FP16 range, and default round-to-nearest floating-point mode. Null pointers,
invalid sizes, and unavailable explicit backends return `false` before writing.
Pass a final `Backend` argument to GEMV, GEMM, or Q8 quantization to override
`Backend::Auto`. Query `best_backend()` or `is_supported(backend)` first.

## Block layout

Each weight block stores 32 codes and reconstructs `d * q + m`. The first four
bytes are binary16 scale and minimum in that order. In the 16-byte payload,
byte `i` holds code `i` in the low nibble and code `i+16` in the high nibble.
Q4_1 totals 20 bytes. Q5_1 inserts four bytes before the payload for 24 bytes
total. Bit `i % 8` in byte `i / 8` of that bitmap supplies code `i`'s fifth bit.
Raw little-endian weight files require a little-endian host or conversion of
the two binary16 fields.

Q8_1 scratch uses FP32 `d` and `s = d * sum(qs)` followed by 32 signed bytes
(40 bytes total). Each block contributes
`(w.d * x.d) * dot(w.qs_unpacked, x.qs) + w.m * x.s`.
Precomputing `s` preserves the contribution of constant weights with zero scale.
The SIMD kernels share inputs across four output columns for GEMV and reuse
unpacked weights across four input rows for GEMM.

## Measurements

AMD Ryzen 7 5800X VM, GCC 13.3, Linux x86-64, `-O3`, AVX2, one thread.
Cells show **ms per call / effective GB/s**. The benchmark warms up and takes
the median of nine timed trials with prequantized inputs. Effective bandwidth
counts packed weights once per call, `N * (K / 32) * sizeof(block) / seconds / 1e9`.
Cache reuse affects these figures. The optional benchmark argument is
`auto`, `scalar`, `avx2`, or `avx-vnni`.

| Format | N × K | M = 1 | M = 4 | M = 8 | M = 16 |
|---|---|---:|---:|---:|---:|
| Q4_1 | 4096 × 4096 | 0.565 / 18.57 | 1.648 / 6.36 | 3.265 / 3.21 | 6.488 / 1.62 |
| Q5_1 | 4096 × 4096 | 0.777 / 16.19 | 1.890 / 6.66 | 3.736 / 3.37 | 7.443 / 1.69 |
| Q4_1 | 5120 × 2304 | 0.393 / 18.75 | 1.120 / 6.58 | 2.229 / 3.31 | 4.442 / 1.66 |
| Q5_1 | 5120 × 2304 | 0.529 / 16.74 | 1.293 / 6.84 | 2.559 / 3.46 | 5.118 / 1.73 |

CTest compares every available backend against scalar for M = 1..16 and
checks the result against dequantized FP32 inputs with double accumulation.
Round-trip SNR on deterministic uniform samples was 24.30 dB (Q4_1),
30.62 dB (Q5_1), and 48.49 dB (Q8_1). This host lacks AVX-VNNI, so its
dedicated kernel compiled and its runtime test was skipped.
