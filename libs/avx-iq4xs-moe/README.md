# avx-iq4xs-moe

A standalone MIT-licensed C++20 library for single-threaded MoE expert inference with 136-byte IQ4_XS weights. Each kernel decodes a weight group once for all **1–8 tokens**. Runtime dispatch checks CPUID and OS support for YMM state, then selects AVX-VNNI, AVX2 or Scalar. Explicit requests for unavailable backends return `false`.

## Build and test

Use CMake 3.21+ on a little-endian host with GCC, Clang or MSVC. No third-party dependencies are required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release -j2 --output-on-failure
./build/bench_iq4xs
```

Multi-config generators place the executable under `build/Release/`. CMake probes the SIMD intrinsics and enables ISA flags per translation unit. Use `-DIQ4XS_SIMD=OFF` for a scalar-only build. With GCC or Clang, run ASan and UBSan together using a separate build.

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ4XS_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

## Calling an expert

Link the CMake target `avx-iq4xs-moe`. This example wraps contiguous packed matrices and uses an existing scratch buffer.

```cpp
#include <avx_iq4xs_moe/iq4xs.hpp>

bool evaluate(std::span<const std::byte> gate, std::span<const std::byte> up,
              std::span<const std::byte> down, std::size_t h, std::size_t i,
              std::size_t m, std::span<const float> x, std::span<float> y,
              std::span<std::byte> scratch) {
    using namespace iq4xs;
    const auto h_bytes = h / QK_K * sizeof(BlockIQ4XS);
    const auto i_bytes = i / QK_K * sizeof(BlockIQ4XS);
    const ExpertView expert{{gate, i, h, h_bytes}, {up, i, h, h_bytes},
                            {down, h, i, i_bytes}};
    return forward(expert, x, y, m, scratch);
}
```

- Keep weight storage alive and immutable. The views accept unaligned addresses and padded row strides in bytes. H and I must be positive multiples of 256. Validation checks dimensions and byte ranges without scanning weights.
- Allocate `scratch_bytes(expert, m)` bytes once per concurrent call. Zero indicates invalid arguments or overflow. Input and output each hold M × H token-major floats. Use separate, non-overlapping buffers.
- `forward` allocates no heap memory. It quantizes input once for gate and up, computes `SiLU(gate) * up`, requantizes that result and applies down. `gemv` accepts caller-quantized `BlockQ8K` rows including the 16 group sums. `gemv_fp32` dequantizes weights and accepts FP32 inputs directly.

## Format and accuracy

Each block holds 256 weights. The first eight bytes contain a binary16 multiplier, two bytes of high scale bits and four bytes of low scale nibbles. In each 32-weight group, byte j holds indices j and j+16 in its low and high nibbles. The decoded weight is `d * (scale6 - 32) * kvalues_iq4nl[index]`.

`pack_iq4xs` encodes supplied fields exactly. For finite FP32 weights, `quantize_iq4xs` fits both signs by least squares, rounds the shared multiplier to binary16 and selects the nearest codebook entry. Different fitting algorithms can produce different valid bytes. The deterministic round-trip test measured 6.48% relative L2 error for IQ4_XS and 0.73% for Q8_K.

## Measured performance

AMD Ryzen 7 5800X, GCC 13.3, Release `-O3`, one thread. Times cover the full forward pass including both activation quantizations. Each result is the median of seven warm samples of at least 5 ms on fixed synthetic weights. Effective GB/s counts the three packed matrices once per batch, using decimal GB. Speedup compares the same batch with Scalar.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 5.495 | 0.287 | 11.66 | 19.17× |
| 2048 | 1024 | 4 | 6.699 | 0.614 | 5.44 | 10.91× |
| 2048 | 1024 | 5 | 7.295 | 0.742 | 4.50 | 9.83× |
| 2048 | 1024 | 8 | 9.168 | 1.148 | 2.91 | 7.99× |
| 5120 | 2304 | 1 | 30.964 | 1.549 | 12.14 | 19.99× |
| 5120 | 2304 | 4 | 37.693 | 3.239 | 5.80 | 11.64× |
| 5120 | 2304 | 5 | 40.564 | 3.882 | 4.84 | 10.45× |
| 5120 | 2304 | 8 | 51.012 | 6.082 | 3.09 | 8.39× |

The measurement host lacked AVX-VNNI. GCC and Clang compiled the native kernel. On AVX2 hosts the parity test also exercises its arithmetic with a scalar model of VPDPBUSD. Tests and benchmarks run native AVX-VNNI when available. MSVC was not tested here.
