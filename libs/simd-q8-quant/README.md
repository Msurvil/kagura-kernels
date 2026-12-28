# simd-q8-quant

MIT-licensed C++20 static library for FP32 and BF16 block quantization and fused
`SiLU(gate) * up`. All kernels use caller-owned buffers and zero heap allocations.
The fused loop overlaps activation and reduction for one block with packing the
previous block. It uses bounded local storage, with no full-size FP32 temporary.

## Build and test

CMake 3.20+ and a C++20 compiler are the only build requirements. For GCC or Clang
with a single-configuration generator, run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/bench_q8_quant

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSIMD_Q8_SANITIZERS=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san --output-on-failure
```

For MSVC with Visual Studio, use `--config Release` when building and `-C Release`
with CTest. The combined ASan/UBSan option requires GCC or Clang.
To embed, use `add_subdirectory(simd-q8-quant)` and link the `simd-q8-quant` target.
Set `BUILD_TESTING=OFF` and `SIMD_Q8_BENCHMARK=OFF` for a library-only build.

## API and storage

```cpp
#include <simd_q8/quant.h>

int main() {
    float gate[35]{1.0f}, up[35]{2.0f}, restored[35]{};
    simd_q8::BlockQ8_1 blocks[simd_q8::block_count(35)];
    simd_q8::fused_swiglu_fp32_to_q8_1(gate, up, blocks, 35);
    simd_q8::dequantize_q8_1_to_fp32(blocks, restored, 35);
    return restored[0] > 1.46f && restored[0] < 1.47f ? 0 : 1;
}
```

Use `quantize_fp32_to_q8_1(src, blocks, n)` for floats and
`quantize_bf16_to_q8_1(src, blocks, n)` for raw `uint16_t` BF16 words.
`swiglu_fp32(gate, up, dst, n)` exposes the same activation for FP32 output.

* `n` counts elements. Allocate `block_count(n)` blocks. Quantizers zero-pad the last
  block, and float outputs write exactly `n` elements. Zero length is a no-op.
  Outputs must be disjoint from inputs. Natural type alignment suffices.
* Each block stores `d`, `s`, then 32 signed bytes in input order. `BlockQ8_1`
  uses two binary16 bit patterns (36 bytes total). Substitute `BlockQ8_1F32`
  for two floats (40 bytes). Dequantization multiplies each byte by the stored scale.
* The optional last argument is `Backend::Auto` by default. `resolve_backend()`
  reports the selection. CPUID and OS vector state checks select `AVX_VNNI`
  (byte dot product for the sum), `AVX2` (also requires FMA and F16C), or `Scalar`.
  Explicit requests fall back to a supported lower level. ISA flags apply only
  to SIMD objects. Set `SIMD_Q8_SIMD=OFF` to build scalar only.

## Numerical contract

With the default IEEE environment (nearest-even, gradual underflow, masked
exceptions), let `a` be the block peak magnitude. For ordinary blocks,
`d = a / 127`, `q = round_even(x * (127 / a))`, and `s = d * sum(q)`.
The sum uses the FP32 scale before header rounding. Headers saturate to finite values.

* NaNs map to zero. Inputs to quantization, including infinite products, clip to
  ±8,319,008 for binary16 headers or ±`0x1.fffffcp127f` for FP32 headers. The latter
  reserves one ULP to keep reconstruction finite. SiLU at negative infinity is zero.
* Zero blocks have all fields zero. The smallest positive scale is the header's
  smallest subnormal. Tiny blocks use direct division by the bounded scale and
  clamp to ±127. Peaks at or below half the smallest scale encode as all zeros.
* SiLU uses a range-reduced exponential polynomial with a double-precision
  fallback below −87. A 602,123-point sweep against double precision measured
  maximum relative error **9.70e-7** for normal results (test limit 1e-5).
  Subnormal results are checked within one FP32 subnormal step. Seeded
  round trips with 36-byte blocks measured 45.42 dB FP32, 45.40 dB BF16 and
  40.94 dB fused SwiGLU SNR.

## Measured performance

AMD Ryzen 7 5800X, Linux x86-64 VM, GCC 13.3, Release `-O3`, AVX2, one thread.
Each call processes a contiguous batch of M × N standard-normal input pairs.
The benchmark checks byte equality with `swiglu_fp32` followed by FP32 quantization.
It reports median latency per batch over 11 warmed samples with alternating order.
Effective decimal GB/s counts both inputs and the 36-byte block output for
both paths, excluding intermediate traffic (9.125 bytes per element).

| N | M | Unfused µs | GB/s | Fused µs | GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 0.648 | 14.43 | 0.525 | 17.80 | 1.23× |
| 1024 | 4 | 2.583 | 14.47 | 2.092 | 17.86 | 1.23× |
| 1024 | 8 | 5.153 | 14.51 | 4.180 | 17.88 | 1.23× |
| 2304 | 1 | 1.451 | 14.49 | 1.177 | 17.85 | 1.23× |
| 2304 | 4 | 5.792 | 14.52 | 4.705 | 17.87 | 1.23× |
| 2304 | 8 | 11.578 | 14.53 | 9.410 | 17.87 | 1.23× |
| 8192 | 1 | 5.153 | 14.51 | 4.178 | 17.89 | 1.23× |
| 8192 | 4 | 20.690 | 14.45 | 16.716 | 17.89 | 1.24× |
| 8192 | 8 | 41.694 | 14.34 | 34.070 | 17.55 | 1.22× |
| 14336 | 1 | 9.012 | 14.52 | 7.314 | 17.89 | 1.23× |
| 14336 | 4 | 36.542 | 14.32 | 29.716 | 17.61 | 1.23× |
| 14336 | 8 | 72.790 | 14.38 | 59.672 | 17.54 | 1.22× |
