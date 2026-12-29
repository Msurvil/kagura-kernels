# avx-fp8-gemv

A standalone MIT-licensed C++20 library for single-threaded GEMV and small-batch
GEMM with OCP FP8 E4M3fn weights. It uses only the standard library and compiler
intrinsics. All buffers are caller-owned. Conversion, quantization and matrix
products allocate no heap memory.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_fp8_gemv

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DAVX_FP8_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

Use CMake 3.20+ with GCC, Clang or MSVC. For multi-configuration generators,
build with `--config Release` and test with `-C Release`. Combined ASan and
UBSan require GCC or Clang with the Unix driver. Set `AVX_FP8_ENABLE_AVX2=OFF`
for a scalar-only build. The benchmark accepts `--scalar`.

## Use

Add this directory with CMake's `add_subdirectory` and link `avx_fp8::gemv`.
All matrices are contiguous and row-major. For weights `W[N,K]` and FP32 inputs
`X[M,K]`, the kernels overwrite FP32 `Y[M,N] = X × dequantize(W)ᵀ`, with
positive N and K and **1 ≤ M ≤ 16**.

```cpp
#include <avx_fp8_gemv.hpp>

int main() {
    using namespace avx_fp8;
    const float source[] = {1, 0, -1, 2, 4, 0};
    const float x[] = {1, 2, 3, 4, 5, 6};
    std::uint8_t weights[6];
    float scales[2], y[4];
    if (!quantize_per_channel(source, 2, 3, weights, scales)) return 1;
    MatrixViewFP8 w{2, 3, 1, 3, weights, scales};
    return gemv_fp8_per_channel(w, x, y, 2) ? 0 : 1;
}
```

| Scaling | View block shape | FP32 scales | Functions |
|---|---|---|---|
| Per output channel | `1, K` | `N` | `quantize_per_channel`, `gemv_fp8_per_channel` |
| Square blocks | `B, B` for B = 64 or 128 | `ceil(N/B) × ceil(K/B)` | `quantize_block_scaled`, `gemv_fp8_block_scaled` |

Pass B after N and K to the block quantizer. Block `(r/B, k/B)` supplies
the scale for weight `(r,k)`. Edge blocks need no padding. The view holds
non-owning spans. Keep them alive and ensure writable buffers do not overlap
other buffers. Invalid dimensions, short spans and unsupported backends
return `false` before any writes.

- The quantizers use the largest finite magnitude in each row or block divided
  by 448, floored at the smallest positive FP32 value. A zero peak uses scale 1.
  Encoding rounds to nearest, ties to even, preserves signed zero and NaNs,
  and saturates overflow and infinities to ±448.
- A zero scale skips the row or block, including NaNs in either operand.
  Elsewhere NaNs propagate. FMA and reduction order can affect FP32 rounding.
- `Backend::Auto` checks CPU and OS support for AVX2 and FMA, falling back
  to the scalar 256-entry LUT. AVX2 unpacks 16 codes at a time and reuses
  scaled weights across up to eight inputs per pass. Pass `Backend::Scalar`
  or `Backend::AVX2` after M to select a path explicitly.

## Measured throughput

Each cell gives **effective GB/s / GFLOP/s** on an AMD Ryzen 7 5800X VM,
one thread, GCC 13.3 `-O3`, AVX2 + FMA. Values are medians of five runs,
each taking the median of nine calls after two warmups. GB/s counts weights,
scales, X and Y once per call, even for two passes. GFLOP/s counts `2MNK`
operations. Both rates use decimal units and exclude quantization.

| Weights | Scaling | M = 1 | M = 4 | M = 8 | M = 16 |
|---|---|---:|---:|---:|---:|
| 4096×4096 | Channel | 8.43 / 16.81 | 6.08 / 48.20 | 3.84 / 60.51 | 1.94 / 60.06 |
| 4096×4096 | 64×64 | 7.91 / 15.76 | 5.77 / 45.77 | 3.65 / 57.47 | 1.85 / 57.30 |
| 4096×4096 | 128×128 | 8.25 / 16.47 | 5.90 / 46.79 | 3.74 / 58.83 | 1.89 / 58.50 |
| 5120×2304 | Channel | 8.44 / 16.81 | 6.02 / 47.62 | 4.02 / 62.88 | 2.05 / 63.03 |
| 5120×2304 | 64×64 | 7.88 / 15.70 | 5.68 / 44.93 | 3.86 / 60.48 | 1.97 / 60.57 |
| 5120×2304 | 128×128 | 8.29 / 16.53 | 5.87 / 46.45 | 3.91 / 61.34 | 1.99 / 61.15 |
