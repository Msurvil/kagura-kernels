# avx-q8k-gemv

MIT-licensed, dependency-free C++20 static library for single-threaded Q8_K
GEMV and small-batch GEMM. All library calls use caller-owned storage and
allocate no heap memory.

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC. CMake probes the SIMD intrinsics
and compiles each supported ISA separately. Set `-DQ8K_SIMD=OFF` for a
scalar-only build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_q8k
```

For Visual Studio, add `--config Release` to the build and `-C Release` to
CTest. The benchmark is in `build/Release`. For ASan and UBSan with GCC or Clang
use a separate build.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DQ8K_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

## API

Link the CMake target `q8k::q8k` after adding this directory with
`add_subdirectory`. The [public header](include/avx_q8k_gemv.h) defines all
buffer and stride units.

```cpp
#include <avx_q8k_gemv.h>

int main() {
    float weights[4 * 256]{}, input[256]{}, out[4]{};
    weights[0] = 2.f;
    input[0] = 3.f;
    q8k::BlockQ8K w[4], x[1];
    q8k::quantize_q8k(weights, w, 4);
    q8k::quantize_q8k(input, x, 1);
    return q8k::gemm_q8k_f32({w, 4, 256}, {x, 1, 256}, out) ? 0 : 1;
}
```

- Output is row-major FP32 `X[M,K] × W[N,K]ᵀ` with `1 ≤ M ≤ 16`, positive
  `N` and positive `K` divisible by 256. Views borrow storage. Optional input
  strides count blocks and the output stride counts floats.
- Each 292-byte block holds an FP32 scale, 256 signed bytes and 16 exact
  signed 16-bit sums of consecutive groups of 16 bytes. After finding the
  peak, the encoder writes bytes and sums together using `absmax / 127` and
  nearest-even rounding. Nonfinite samples map to zero. The FP32 oracle
  `dequantize_q8k` computes `d * qs[i]`. External blocks may use negative
  scales and the full signed-byte range. Their sums must be valid.
- CPUID and OS YMM state select AVX-VNNI, AVX2 or scalar. Unavailable
  backend requests use the best supported path. SIMD kernels tile four
  weight rows across M, processing pairs of inputs in registers. AVX2
  widens before multiplication. AVX-VNNI uses the input sums to remove the
  unsigned weight bias. Both accumulate scaled block dots in order with
  FP contraction disabled.

## Measurements

AMD Ryzen 7 5800X VM, GCC 13.3, Release `-O3`, AVX2, one thread. Each time
is the median of nine warmed samples of at least 30 ms each, excluding
quantization. GB/s counts the packed weight matrix once per call. GFLOP/s
counts `2 × N × K × M` equivalent operations. Cache residency and VM load
affect timings. Run `bench_q8k [auto|scalar|avx2|vnni]` to measure locally.

| N × K | M | ms | GB/s | GFLOP/s |
|---|---:|---:|---:|---:|
| 4096 × 4096 | 1 | 0.3561 | 53.74 | 94.22 |
| 4096 × 4096 | 4 | 0.9545 | 20.05 | 140.61 |
| 4096 × 4096 | 8 | 1.7970 | 10.65 | 149.38 |
| 4096 × 4096 | 16 | 3.4883 | 5.49 | 153.91 |
| 5120 × 2304 | 1 | 0.2384 | 56.43 | 98.94 |
| 5120 × 2304 | 4 | 0.6741 | 19.96 | 140.00 |
| 5120 × 2304 | 8 | 1.5480 | 8.69 | 121.92 |
| 5120 × 2304 | 16 | 3.1080 | 4.33 | 121.45 |

The deterministic round-trip test measured 47.829 dB SQNR. GCC and Clang
passed the scalar, AVX2, auto and VNNI model tests. The model substitutes
a software dot for VPDPBUSD. Native AVX-VNNI was compiled and skipped on
this CPU. MSVC was not available for testing.
