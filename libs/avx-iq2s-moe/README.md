# avx-iq2s-moe

A standalone C++20 static library for single-threaded IQ2_S matrix-vector products
and gated MoE experts with 1–8 tokens. Each SIMD kernel decodes a group of 32
weights once and reuses it across the batch. The library uses no heap allocation.

## Build and test

Use CMake 3.20+ and a C++20 compiler. GCC and Clang release builds use `-O3`.
For MSVC use a recent x64 toolchain and add `--config Release` to the build and
`-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_iq2s

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ2S_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j2 --output-on-failure
```

CMake probes SIMD intrinsics and applies ISA flags to individual source files.
`Backend::Auto` checks CPUID and OS support for YMM state, then selects AVX-VNNI,
AVX2 or scalar in that order. An explicit unavailable backend returns `false`.
Use `-DIQ2S_ENABLE_SIMD=OFF` for a scalar-only build. Avoid global ISA flags
when building binaries for multiple CPUs.

## Using an expert

Link the `avx-iq2s-moe` target. The following example accepts borrowed weight
bytes and contiguous token-major FP32 input and output of shape `[M,H]`.

```cpp
#include <avx_iq2s_moe/iq2s.hpp>
#include <vector>

bool evaluate(std::span<const std::byte> gate, std::span<const std::byte> up,
              std::span<const std::byte> down, std::size_t H, std::size_t I,
              std::size_t M, std::span<const float> x, std::span<float> y) {
    iq2s::ExpertView e{{gate, I, H}, {up, I, H}, {down, H, I}};
    const auto n = iq2s::scratch_bytes(e, M);
    if (!n) return false;
    std::vector<std::byte> scratch(n); // allocate once and reuse across calls
    return iq2s::forward(e, M, x, y, scratch);
}
```

- H and I must be positive multiples of 256. Each row consists of 82-byte
  little-endian blocks. The optional fourth member of `MatrixView` sets the row
  stride in bytes, with zero for contiguous rows. Unaligned storage is supported.
- Keep all three matrices alive and read-only. Each concurrent call needs its
  own scratch. Scratch must be disjoint from inputs, outputs and weights.
  `forward` permits in-place output, while GEMV requires separate buffers.
- `forward` quantizes x to Q8_K, computes `SiLU(gate · x) * (up · x)` elementwise,
  requantizes that product, and applies down. Use finite inputs and weight scales.
  View validation checks shapes, strides and buffer extents without scanning weights.
- `quantize_q8_k` writes caller-owned `BlockQ8K` storage using symmetric rounding
  with a positive scale and 16 signed sums per block. `gemv` accepts these blocks
  or external Q8_K, including signed scales and −128. `gemv_f32` dequantizes weights
  and uses FP32 activations as an independent reference.

## Format

`BlockIQ2S` stores a binary16 scale, 32 low index bytes, 32 sign bytes, eight
high index bytes and eight packed scale bytes. Each 10-bit index selects eight
magnitudes from the complete `constexpr iq2s_grid`. A set bit negates a weight.
Each consecutive group of 16 uses `d * (0.5 + nibble) * 0.25`, low nibble first.
`pack` checks index and scale ranges. The offline `quantize_iq2s` helper searches
all codes and nibble scales at fixed d and refines d by least squares.
`dequantize` expands one block to 256 floats.

## Measurements

AMD Ryzen 7 5800X virtual CPU, GCC 13.3, Linux x86-64, one thread. Times are
milliseconds per complete expert batch, including both Q8_K conversions and SiLU.
The benchmark uses deterministic synthetic blocks, warms up, takes the median of
seven samples and checks SIMD outputs against scalar. Effective GB/s counts
`3 * H * I * 82 / 256` weight bytes once per batch.

| H | I | M | Scalar ms | AVX2 ms | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 4.947 | 0.463 | 4.351 | 10.68× |
| 2048 | 1024 | 4 | 8.467 | 0.710 | 2.838 | 11.93× |
| 2048 | 1024 | 5 | 9.647 | 0.815 | 2.473 | 11.84× |
| 2048 | 1024 | 8 | 13.215 | 1.381 | 1.459 | 9.57× |
| 5120 | 2304 | 1 | 28.107 | 2.587 | 4.382 | 10.87× |
| 5120 | 2304 | 4 | 47.594 | 3.935 | 2.881 | 12.10× |
| 5120 | 2304 | 5 | 54.767 | 4.522 | 2.507 | 12.11× |
| 5120 | 2304 | 8 | 74.167 | 7.339 | 1.545 | 10.11× |

AVX-VNNI compiled with GCC 13 and Clang 18. This CPU lacks native AVX-VNNI,
so CTest skipped its native test and the benchmark omitted its timings.
A separate AVX2 model of the four-product instruction exercised the VNNI
scale and accumulation path for all eight batch sizes. Native tests run
automatically on capable machines.

MIT licensed. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the codebook attribution.
