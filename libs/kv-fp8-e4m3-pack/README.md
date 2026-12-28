# kv-fp8-e4m3-pack

MIT-licensed C++20 static library for KV caches. No external dependencies or heap
allocations in the kernels. A 128-element head takes 136 bytes with two 64-value
blocks, including their FP32 scales. Direct dot products decode keys in registers.

## Use

Add the project with CMake `add_subdirectory(kv-fp8-e4m3-pack)` and link
`target_link_libraries(my_target PRIVATE kv_fp8::kv_fp8)`.

```cpp
#include <kv_fp8/kv_fp8.hpp>

int main() {
    float key[128]{1.0f}, query[128]{2.0f}, restored[128]{};
    kv_fp8::Block<64> packed[2];
    float score = 0;
    for (int b = 0; b < 2; ++b) {
        kv_fp8::pack_fp32_to_fp8_block(key + 64*b, packed[b]);
        score += kv_fp8::dot_fp32_fp8_block(query + 64*b, packed[b]);
        kv_fp8::unpack_fp8_block_to_fp32(packed[b], restored + 64*b);
    }
    return score == 2.0f && restored[0] == 1.0f ? 0 : 1;
}
```

`Block<B>` holds a float scale followed by B bytes (B = 32 or 64). Use
non-overlapping buffers of at least B elements. No special SIMD alignment is
needed. `bf16_head_to_fp32<D>` and `fp16_head_to_fp32<D>` widen raw
`uint16_t` arrays into caller-provided floats for D = 64, 128, 192 or 256.

The optional last kernel argument is `Backend::Auto`, `Scalar` or `AVX2`.
`selected_backend()` reports the default. Runtime CPU and OS checks guard
AVX2, with scalar fallback even for an explicit AVX2 request. Only the SIMD
source uses AVX2 compiler flags. Set `-DKV_FP8_ENABLE_AVX2=OFF` for scalar only.

## Numerical contract

- OCP E4M3fn uses bias 7, three fraction bits, signed zeros and subnormals
  down to 2⁻⁹. `fp32_to_e4m3fn` rounds to nearest, ties to even, saturating
  overflow and infinities to ±448. Signed NaNs encode as 0x7F or 0xFF.
  `e4m3fn_to_fp32` and the 256-entry `e4m3fn_lut` are constexpr.
- Scale is the largest finite absolute value divided by 448, floored at the
  smallest positive FP32 subnormal. Blocks without a nonzero finite value use 1.
  Packing rounds the FP32 quotient `x / scale` to FP8. Unpacking multiplies
  the decoded float by the scale.
- Dot products accumulate `query[i] * (decode(key[i]) * scale)` in eight FP32
  lanes by index modulo eight, then reduce at strides 4, 2 and 1. Both backends
  use separate multiplies and adds and return a canonical quiet NaN for NaN
  scores. No attention normalization is applied. Use the default IEEE FP32
  environment with round-to-nearest-even and gradual underflow.

## Build and verify

CMake 3.20+ with GCC, Clang or MSVC. For multi-configuration generators pass
`--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_kv_fp8

# GCC or Clang
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKV_FP8_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

CTest covers every FP8 code and rounding boundary, all BF16 and FP16 inputs,
bitwise kernel parity, and error bounds. On seeded Gaussian blocks the measured
value and score SNRs were 31.9–32.4 dB. With one sample amplified 48× per block,
the remaining values retained 31.6 dB SNR. Tests require over 30 dB.

## Measured throughput

Ryzen 7 5800X VM, GCC 13.3 `-O3`, single thread, D = 128, B = 64.
Each cell gives **ns/head · GB/s** (decimal), median of seven warmed batches.

| Backend | Sequence | Pack | Unpack | Direct dot |
|---|---:|---:|---:|---:|
| Scalar | 1,024 | 319.60 · 2.03 | 31.93 · 20.29 | 80.03 · 1.70 |
| Scalar | 8,192 | 320.31 · 2.02 | 32.05 · 20.22 | 80.35 · 1.69 |
| Scalar | 32,768 | 319.48 · 2.03 | 31.12 · 20.82 | 74.31 · 1.83 |
| AVX2 | 1,024 | 67.27 · 9.63 | 17.44 · 37.15 | 26.18 · 5.19 |
| AVX2 | 8,192 | 67.70 · 9.57 | 17.28 · 37.50 | 26.52 · 5.13 |
| AVX2 | 32,768 | 67.49 · 9.60 | 17.50 · 37.03 | 26.36 · 5.16 |

The benchmark runs both block sizes. Effective bandwidth counts FP32 and packed
bytes for pack/unpack (648 bytes/head here). Dot reuses a single query and
counts packed key reads only (136 bytes/head). Cache residency and CPU frequency
affect results.
