# avx-mxfp4-gemv

A dependency-free C++20 static library for OCP MXFP4 weights and FP32 vectors.
It packs and unpacks weights, computes dot products, and runs single-threaded
GEMV for batches of 1–16. All valid calls use caller-owned buffers and allocate
no heap memory. [MIT license](LICENSE).

## Build and test

Use CMake 3.20+ with GCC, Clang, or MSVC. The following commands use a
single-configuration generator.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_mxfp4
./build/bench_mxfp4 scalar

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMXFP4_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

The sanitizer option requires GCC or Clang. With Visual Studio, add
`--config Release` to the build command and `-C Release` to CTest.
Only the SIMD source is compiled for AVX2/FMA. Runtime dispatch checks CPU
and OS support. Set `-DMXFP4_ENABLE_AVX2=OFF` for a scalar-only build.

## Usage

Link the CMake target `mxfp4` and include [mxfp4.hpp](include/mxfp4.hpp).
For row-major weights W[N,K] and inputs X[M,K], the output is Y[M,N] = X Wᵀ.
Each row contains K/32 contiguous blocks. K must be divisible by 32.

```cpp
#include <array>
#include <mxfp4.hpp>

int main() {
    std::array<float, 2 * 32> w{2.f};
    std::array<mxfp4::BlockMXFP4, 2> blocks{};
    mxfp4::quantize_fp32_to_mxfp4(w, blocks);

    std::array<float, 32> x{1.f};
    std::array<float, 2> y{};
    mxfp4::gemv_mxfp4_fp32({blocks, 2, 32}, x, y, 1);
    return y[0] == 2.f && y[1] == 0.f ? 0 : 1;
}
```

Use disjoint input and output spans of the exact sizes. All operations accept
an optional final `Backend` argument (`Auto`, `Scalar`, or `AVX2`). Invalid shapes
and unavailable explicit backends throw `std::invalid_argument`.
`backend_available()` checks a selection and `best_backend()` reports the automatic choice.

## Numerical conventions

- Each 17-byte block starts with E8M0, followed by 16 bytes with the even
  element in the low nibble. Bit 3 is the sign, including for zero. Bits 0–2
  select 0, 0.5, 1, 1.5, 2, 3, 4, or 6.
- Scale is `2^(e8m0 - 127)`, including `2^-127` at byte zero. Byte 255 decodes
  the whole block to NaNs. Packing any NaN or infinity emits 255 and zero payload.
- For a finite nonzero block, the scale exponent is
  `max(-127, floor(log2(max_abs)) - 2)`. All-zero blocks use byte zero.
  Normalized values round to nearest with ties to even and saturate at ±6.
- AVX2 decodes weights with byte shuffles and reuses them across up to eight
  vectors. Both paths use eight FP32 FMA lanes and the same reduction order.
  Use the default IEEE rounding mode with gradual underflow and fast math disabled.

## Measurements

AMD Ryzen 7 5800X VM, GCC 13.3, Release `-O3`. Each cell gives **ms / GB/s**
for the median of nine calls after two warmups. Logical bandwidth counts
each input and output once per call, including packed weights once per batch.
Pack and dequantization are independent of M.

| Operation | 4096×4096 AVX2/FMA | 4096×4096 Scalar | 5120×2304 AVX2/FMA | 5120×2304 Scalar |
|---|---:|---:|---:|---:|
| Pack | 7.045 / 10.792 | 24.275 / 3.132 | 4.937 / 10.827 | 17.128 / 3.121 |
| Dequantize | 3.204 / 23.730 | 9.973 / 7.623 | 1.973 / 27.091 | 7.025 / 7.609 |
| GEMV M=1 | 1.520 / 5.885 | 42.574 / 0.210 | 1.080 / 5.832 | 34.639 / 0.182 |
| GEMV M=4 | 2.237 / 4.043 | 131.248 / 0.069 | 1.540 / 4.146 | 106.706 / 0.060 |
| GEMV M=8 | 4.510 / 2.034 | 260.463 / 0.035 | 2.962 / 2.196 | 184.602 / 0.035 |
| GEMV M=16 | 9.036 / 1.044 | 527.995 / 0.018 | 5.925 / 1.138 | 368.476 / 0.018 |

The seeded round-trip test measured **18.85 dB** SNR on 131,072 values.
CTest covers all 16 codes, all 256 scale bytes, rounding boundaries, and
bitwise agreement across all 16 batch sizes on AVX2/FMA hardware.
