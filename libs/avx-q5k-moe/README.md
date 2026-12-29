# avx-q5k-moe

Standalone MIT-licensed C++20 kernels for one MoE expert and 1–8 tokens.
Each weight block is decoded once per batch. The forward pass computes
`down(SiLU(gate(x)) * up(x))` with Q8_K activations and FP32 outputs.
It uses caller-owned memory and performs no heap allocation.

## Build and test

Use CMake 3.20+ and a C++20 compiler. GCC, Clang and MSVC have separate
per-source SIMD flags. Runtime dispatch checks CPUID and OS vector state
and prefers AVX-VNNI, then AVX2, then scalar. Unsupported tests are skipped.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_q5k

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQ5K_SANITIZE=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j2 --output-on-failure
```

The combined ASan/UBSan option requires GCC or Clang. For multi-config
generators use `--config Release` when building and `-C Release` with CTest.
Use `-DQ5K_SIMD=OFF` for a scalar-only library.

## Use

Link `q5k::q5k` from CMake with `add_subdirectory`. A `MatrixView` holds a
read-only byte span, row count, column count and byte stride. Both expert
dimensions must be positive multiples of 256. Rows can be unaligned or padded.
Keep weight storage alive and unchanged during calls.

```cpp
#include <q5k/q5k.hpp>
#include <vector>

bool evaluate(q5k::MatrixView gate, q5k::MatrixView up, q5k::MatrixView down,
              std::size_t m, std::span<const float> x, std::span<float> y,
              std::vector<std::byte>& scratch) {
    const q5k::ExpertView expert{gate, up, down}; // [I,H], [I,H], [H,I]
    const auto n = q5k::scratch_bytes(expert, m);
    if (!n) return false;
    if (scratch.size() < n) scratch.resize(n); // Reuse caller storage.
    return q5k::forward(expert, m, x, y, scratch);
}
```

Input and output are contiguous token-major `[M,H]` arrays and may coincide.
Give each concurrent call separate scratch. Invalid views, short buffers and
explicitly requested unavailable backends return failure. Use `available(backend)`
or `best_backend()` to query dispatch.

- Each little-endian 176-byte block holds 256 weights. A group of 32 decodes
  as `d * scale * q - dmin * min` using FP16 factors, 6-bit scales and minima,
  and unsigned 5-bit codes. Dense row stride is `cols / 256 * 176` bytes.
- `pack_q5k` accepts raw codes. `quantize_q5k` fits ranges that include zero.
  `dequantize_q5k` and `gemv_reference` provide the FP32 oracle.
- For a single matrix, pass finite inputs to `quantize_q8k` with space for
  `M * cols / 256` activation blocks, then call `gemv` with `M * rows` outputs.
  The integer kernels apply the minimum correction using the Q8_K group sums.

## Measurements

Single thread, Ryzen 7 5800X VM, GCC 13.3, Release `-O3`. Each entry is
the median of seven warmed trials of the full forward pass, including both
activation quantizations. Effective GB/s counts each of the three matrices
once per batch, using `3 * H * I * 176 / 256` bytes. Timing varies with CPU load.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 1.700 | 0.297 | 14.58 | 5.73× |
| 2048 | 1024 | 4 | 3.392 | 0.577 | 7.49 | 5.88× |
| 2048 | 1024 | 5 | 4.449 | 0.711 | 6.08 | 6.25× |
| 2048 | 1024 | 8 | 5.817 | 0.812 | 5.32 | 7.16× |
| 5120 | 2304 | 1 | 8.723 | 1.546 | 15.74 | 5.64× |
| 5120 | 2304 | 4 | 18.516 | 2.719 | 8.95 | 6.81× |
| 5120 | 2304 | 5 | 21.164 | 2.934 | 8.29 | 7.21× |
| 5120 | 2304 | 8 | 27.066 | 3.911 | 6.22 | 6.92× |

All AVX2 benchmark outputs equaled scalar outputs. In the deterministic tests
for M=1–8, maximum relative RMS errors against the FP32 oracle were 0.40%
for GEMV and 1.76% for the expert. GCC 13 and Clang 18 built both SIMD paths.
This CPU lacks AVX-VNNI, so native AVX-VNNI tests and timings require another CPU.
MSVC was not exercised here.
