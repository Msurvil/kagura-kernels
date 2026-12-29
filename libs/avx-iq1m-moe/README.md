# avx-iq1m-moe

Standalone MIT-licensed C++20 kernels for a single gated MoE expert. Each call
handles **1–8 tokens**, sharing decoded weights across the batch. The library
reads the original IQ1_M bytes directly and uses caller-owned scratch. It has
no external dependencies, worker threads or heap allocations.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_iq1m

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DIQ1M_SANITIZE=ON -DIQ1M_BENCH=OFF
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

Link the CMake target `avx-iq1m-moe`. GCC, Clang and MSVC builds probe the SIMD
intrinsics and compile each backend separately. With a multi-config generator,
add `--config Release` to the build and `-C Release` to CTest. Combined sanitizers
require GCC or Clang. Use `-DIQ1M_SIMD=OFF` for a scalar-only build.

## Borrowing an expert

```cpp
#include <avx_iq1m/iq1m.hpp>
#include <vector>

bool run(std::span<const std::byte> gate, std::span<const std::byte> up,
         std::span<const std::byte> down, std::span<const float> x,
         std::span<float> y, std::size_t m, std::vector<std::byte>& workspace) {
    using namespace avx_iq1m;
    constexpr std::size_t H = 2048, I = 1024;
    constexpr auto hrow = H / QK_K * sizeof(BlockIQ1M);
    constexpr auto irow = I / QK_K * sizeof(BlockIQ1M);
    ExpertView e{{gate, I, H, hrow}, {up, I, H, hrow}, {down, H, I, irow}};
    const auto n = scratch_bytes(e, m);
    if (!n) return false;
    if (workspace.size() < n) workspace.resize(n);
    return forward(e, x, y, m, workspace);
}
```

- Keep the weight storage alive. Strides are in bytes and may include padding.
  Both H and I must be positive multiples of 256. Validation checks shapes,
  strides and buffer extents. Supply finite weights and activations.
- Inputs and outputs are contiguous token-major `[M,H]` floats. Reserve scratch
  once for the largest batch. Give concurrent calls separate scratch and output
  buffers, disjoint from all other storage.
- Forward quantizes the input to Q8_K once, computes `SiLU(gate × x) * (up × x)`
  elementwise, quantizes this intermediate and applies `down`. Use `quantize_q8k`
  and `matmul` for individual projections. Each Q8_K block includes 16 sums of
  16 signed values. Supply valid sums if constructing blocks yourself.
- `Backend::Auto` checks CPUID and OS vector state, preferring AVX-VNNI, then
  AVX2, then scalar. A forced unavailable backend or invalid argument returns
  `false`. Check `available()` before forcing a backend.

## Format and oracle

Each 56-byte block stores 256 weights (1.75 bits per weight). Each `qh` nibble
extends a `qs` byte to an 11-bit grid index and selects a delta of +1/8 or
−1/8. Each little-endian scale word holds four 3-bit codes in its low 12 bits.
The four **high nibbles** form one 16-bit FP16 scale, least significant first.
A weight is `d * (2 * code + 1) * (grid_value + delta)`.

`pack_block` and `unpack_block` preserve the exact fields. `quantize_block` is
an offline search helper. `dequantize` and `gemv_fp32` provide the FP32 oracle.
The constexpr table in `<avx_iq1m/grid.hpp>` expands 2,048 ternary ranks.
See [NOTICE](NOTICE) for the MIT-licensed format data and its checksum.

## Measured throughput

AMD Ryzen 7 5800X, GCC 13.3, Linux, `-O3`, one thread. Median of five timed
samples after warm-up on synthetic packed weights. Each call includes both
quantizations, all three projections and SiLU. Effective GB/s counts the
packed weights once per batch, using `3 * H * I * 56 / 256` bytes.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 3.636 | 0.542 | 2.54 | 6.71× |
| 2048 | 1024 | 4 | 10.144 | 0.939 | 1.47 | 10.81× |
| 2048 | 1024 | 5 | 12.363 | 1.111 | 1.24 | 11.13× |
| 2048 | 1024 | 8 | 19.295 | 1.551 | 0.89 | 12.44× |
| 5120 | 2304 | 1 | 20.410 | 2.992 | 2.59 | 6.82× |
| 5120 | 2304 | 4 | 57.683 | 5.245 | 1.48 | 11.00× |
| 5120 | 2304 | 5 | 69.092 | 5.468 | 1.42 | 12.64× |
| 5120 | 2304 | 8 | 92.962 | 7.223 | 1.07 | 12.87× |

The measurement host lacks AVX-VNNI. Its kernel compiled and the tests checked
the same byte scaling and reduction with a software model of `VPDPBUSD`.
Native parity and timing run automatically on supported CPUs.
