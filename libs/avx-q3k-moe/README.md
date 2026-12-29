# avx-q3k-moe

Standalone MIT-licensed C++20 library for single-threaded Q3_K matrix-vector
products and gated MoE experts with 1–8 tokens. SIMD kernels unpack each weight
group once per batch. The caller owns all weights, activations and scratch.

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC. For a multi-config generator, add
`--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_q3k

# Separate GCC/Clang sanitizer build
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DQ3K_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j2 --output-on-failure
```

CMake probes the compiler intrinsics for each isolated SIMD translation unit.
`Backend::Auto` checks CPUID and OS vector state, preferring AVX-VNNI, then
AVX2, then Scalar. An unavailable explicit backend returns `false`. Use
`-DQ3K_SIMD=OFF` for a scalar-only build. Avoid global ISA flags such as
`-march=native` when building portable binaries.

## API

Link `q3k::q3k` via `add_subdirectory`. The [public header](include/q3k/q3k.hpp)
also provides `pack_q3k`, quantizers, FP32 dequantization and the `gemv_f32`
oracle. For `matvec`, quantize contiguous token-major inputs into caller-owned
`BlockQ8K` storage with `quantize_q8k`. External Q8_K blocks must include valid
sums of each 16 activation codes.

```cpp
#include <q3k/q3k.hpp>
#include <vector>

bool run(q3k::MatrixView gate, q3k::MatrixView up, q3k::MatrixView down,
         std::size_t m, std::span<const float> x, std::span<float> y,
         std::vector<std::byte>& scratch) {
    const q3k::ExpertView expert{gate, up, down};
    const auto bytes = q3k::scratch_bytes(expert, m);
    if (bytes == 0) return false;
    if (scratch.size() < bytes) scratch.resize(bytes);  // reuse on subsequent calls
    return q3k::forward(expert, m, x, y, scratch);
}
```

- A `MatrixView{bytes, rows, cols, stride_bytes}` borrows row-major storage.
  Its byte span must cover the last row. Padded strides and unaligned addresses
  work. A tight stride is `cols / 256 * 110`.
- Each standard little-endian Q3_K block holds 32 high-mask bytes, 64 low-bit
  bytes, 12 scale bytes and a binary16 multiplier. Each group of 16 weights
  decodes as `d * (scale6 - 32) * (code3 - 4)`.
- Gate and up have shape `[I,H]`, down has shape `[H,I]`. Both dimensions are
  positive multiples of 256. Input and output are contiguous FP32 `[M,H]`.
  Forward quantizes the input, computes `SiLU(gate(x)) * up(x)`, requantizes
  that product and applies down. It performs no heap allocation.
- Keep backing storage alive, use disjoint buffers and give concurrent calls
  separate scratch and outputs. Views validate shapes and extents, leaving
  weight contents to the caller.

## Measured full expert performance

Ryzen 7 5800X VM, GCC 13.3, Linux x86-64, Release `-O3`, one thread.
Median of seven timed samples after warmup, including both activation
quantizations and SiLU. Effective GB/s counts the three packed matrices once
per batch (`3 * H * I * 110 / 256` bytes). Repeated calls can hit cache.

| H | I | M | Scalar ms | AVX2 ms | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 9.266 | 0.236 | 11.45 | 39.23× |
| 2048 | 1024 | 4 | 15.039 | 0.436 | 6.20 | 34.46× |
| 2048 | 1024 | 5 | 16.844 | 0.512 | 5.28 | 32.92× |
| 2048 | 1024 | 8 | 22.807 | 0.711 | 3.80 | 32.09× |
| 5120 | 2304 | 1 | 51.704 | 1.163 | 13.07 | 44.44× |
| 5120 | 2304 | 4 | 73.280 | 1.963 | 7.75 | 37.32× |
| 5120 | 2304 | 5 | 81.762 | 2.306 | 6.59 | 35.45× |
| 5120 | 2304 | 8 | 127.813 | 3.693 | 4.12 | 34.61× |

The test host lacked AVX-VNNI. CTest and the benchmark exercise it automatically
on supported machines. GCC 13 and Clang 18 builds were tested here. MSVC was
unavailable.
