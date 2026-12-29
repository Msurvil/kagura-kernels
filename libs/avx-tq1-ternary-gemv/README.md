# avx-tq1-ternary-gemv

MIT-licensed C++20 static library for small-batch inference with ternary weights
and signed Q8 activations. No third-party dependencies. Packing, quantization,
dequantization and GEMV use caller-owned buffers and fixed-size stack storage.

## Build and verify

With CMake 3.20+ and GCC, Clang or MSVC, build and test with one job.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_tq1
./build-release/bench_tq1 scalar
```

For Visual Studio add `--config Release` to the build and `-C Release` to
CTest. The benchmark is in `build-release/Release`. To run ASan and UBSan
with GCC or Clang, use a separate build directory.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTQ1_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

Link the CMake target `tq1::tq1` after `add_subdirectory`. To build only the
library set `-DBUILD_TESTING=OFF -DTQ1_BUILD_BENCHMARK=OFF`. Set
`-DTQ1_ENABLE_SIMD=OFF` for a portable scalar-only build.

## API and layout

```cpp
#include <tq1/tq1.hpp>

int main() {
    float weights[256]{};
    weights[0] = -256.0f;  // block mean absolute value is 1
    tq1::BlockTQ1 w;
    tq1::quantize_fp32_to_tq1(weights, &w);
    tq1::BlockQ8 x{};
    x.qs[0] = 7;
    x.d = 0.5f;
    float y;
    if (!tq1::gemv_tq1_q8(&w, &x, &y, 1, 1, 256)) return 1;
    return y == -3.5f ? 0 : 1;
}
```

`gemv_tq1_q8(W, X, Y, M, N, K, backend)` computes row-major
**Y[M,N] = X[M,K] × W[N,K]ᵀ**. Each row contains K/256 consecutive blocks.
M is 1–16, N is positive, and K is a positive multiple of 256. Each Q8 block
has 256 signed bytes (−128 through 127) and a float scale. Each integer block
dot is scaled by both block scales and accumulated in FP32. Output must be
disjoint from both inputs. Null pointers, invalid shapes and unavailable
explicit backends return `false` without writing output.

- `quantize_fp32_to_tq1(src, dst, blocks)` accepts finite floats. Each block
  uses the unrounded absolute mean for the ±mean/2 thresholds, with ties
  away from zero. A zero block yields zero trits and scale. The stored mean
  is capped at 65504 and rounded to binary16. `dequantize_tq1_to_fp32`
  returns exactly zero or the signed stored scale. Both default to one block.
- `pack_tq1` and `unpack_tq1` use logical trit order. Each byte encodes
  Σ(tⱼ + 1)3ʲ, least significant trit first. To decode byte `b`, read digit
  `j` into weight `base + (b - first) + j * stride` using the table below.

| Bytes | First | Base | Stride | Digits per byte |
|---|---:|---:|---:|---:|
| 0–31 | 0 | 0 | 32 | 5 |
| 32–47 | 32 | 160 | 16 | 5 |
| 48–51 | 48 | 240 | 4 | 4 |

Five trits per byte cost 1.6 bits/weight. The four unused digit positions
bring the 52-byte payload to 1.625 bits/weight. The native-endian FP16 scale
at byte 52 brings `sizeof(BlockTQ1)` to **54 bytes**, or **1.6875 bits/weight**.

## Kernels

The default `Backend::Auto` caches the first available backend in the order
AVX-VNNI, AVX2, Scalar. CMake probes compiler support per translation unit.
Runtime checks cover CPUID, POPCNT and OS support for XMM/YMM state.
Use `best_backend()` and `backend_available()` to inspect dispatch.

Each weight block is decoded once for all M rows. Both SIMD kernels unpack
trits with integer multiply-shifts. AVX2 selects, negates or zeroes Q8 bytes
with `VPSIGNB`, corrects −128 negation, and widens pairwise sums with unit
coefficients. AVX-VNNI transfers signs to trits and uses VEX `VPDPBUSD`
with unsigned activation magnitudes. These ternary dots need only signed
contributions and zeros. Floating-point multiplies apply block scales.

## Measured performance

GCC 13.3, Release `-O3`, one thread, AMD Ryzen 7 5800X VM. Median of 11
warm samples per case, checked against Scalar before timing. GB/s counts
the packed weights once per call, including scales. Effective GOPS counts
2MNK operations per call. Both use decimal units. The host lacked AVX-VNNI,
so CTest skipped that native backend. Timings vary with CPU and cache state.

| N × K | M | Scalar ms | AVX2 ms | AVX2 GB/s | AVX2 GOPS |
|---|---:|---:|---:|---:|---:|
| 4096 × 4096 | 1 | 10.110 | 1.127 | 3.139 | 29.76 |
| 4096 × 4096 | 4 | 16.842 | 2.291 | 1.545 | 58.59 |
| 4096 × 4096 | 8 | 24.105 | 3.908 | 0.905 | 68.68 |
| 4096 × 4096 | 16 | 38.719 | 7.445 | 0.475 | 72.11 |
| 5120 × 2304 | 1 | 6.444 | 0.775 | 3.212 | 30.45 |
| 5120 × 2304 | 4 | 11.838 | 1.490 | 1.670 | 63.35 |
| 5120 × 2304 | 8 | 15.993 | 2.290 | 1.086 | 82.41 |
| 5120 × 2304 | 16 | 23.731 | 4.235 | 0.588 | 89.13 |
