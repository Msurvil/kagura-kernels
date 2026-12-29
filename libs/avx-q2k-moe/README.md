# avx-q2k-moe

Standalone MIT-licensed C++20 kernels for one gated MoE expert, with no external
dependencies. Each projection unpacks a Q2_K weight block once for **1–8 tokens**.
Runtime dispatch checks CPU features and OS vector state, preferring AVX-VNNI,
then AVX2, then portable scalar code. Forced unavailable backends return
`Status::unsupported_backend`.

## Build and test

Use CMake 3.21+ with GCC, Clang, or MSVC. Each SIMD file has its own compiler
flags and intrinsic probe. Use `-DQ2K_ENABLE_SIMD=OFF` for a scalar-only build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j2
ctest --test-dir build-release -C Release -j2 --output-on-failure
./build-release/bench_q2k

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQ2K_SANITIZE=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j2 --output-on-failure
```

The sanitizer option targets GCC and Clang. Multi-configuration generators place
the release benchmark under `build-release/Release/`. CTest skips unavailable ISAs.

## Using an expert

Link the CMake target `q2k::moe` after `add_subdirectory`. Keep all three weight
buffers alive. The example uses dense blocks. For mapped or padded rows, supply
`MatrixView{bytes, rows, cols, row_stride_bytes}` directly, even at odd addresses.

```cpp
#include <avx_q2k_moe/q2k.hpp>
#include <vector>

q2k::Status run(std::span<const q2k::BlockQ2K> gate,
                std::span<const q2k::BlockQ2K> up,
                std::span<const q2k::BlockQ2K> down,
                std::span<const float> input, std::span<float> output) {
    constexpr std::size_t H = 2048, I = 1024, M = 4;
    const q2k::ExpertView expert{
        q2k::MatrixView::dense(gate, I, H),
        q2k::MatrixView::dense(up, I, H),
        q2k::MatrixView::dense(down, H, I)};
    if (!expert.valid()) return q2k::Status::invalid_argument;
    std::vector<std::byte> scratch(q2k::scratch_bytes(expert, M));
    return q2k::forward(expert, input, M, output, scratch);
}
```

Allocate scratch once per concurrent call and reuse it across iterations.
The library allocates no heap memory. H and I must be positive multiples of 256.
Input and output are contiguous token-major arrays of M × H floats. They may
coincide in `forward`. Keep all other buffers disjoint. Forward quantizes the
input to Q8_K, computes `SiLU(gate(x)) * up(x)`, requantizes that product, and
applies down. Use `quantize_q8k` and `matmul` for a single projection, or
`gemv_f32` for a reference calculation with unquantized activations.

Each little-endian 84-byte block stores 16 scale/min bytes, 64 packed code bytes
and binary16 `d` and `dmin`. For index `128*h + 32*p + j`, the code is
`(qs[32*h + j] >> (2*p)) & 3`. Each group of 16 decodes as
`d * (sm & 15) * code - dmin * (sm >> 4)`. Use `pack_q2k` for supplied codes,
`quantize_q2k` for min/max fitting, and `dequantize_q2k` to recover FP32 values.

## Measured full forward

Single thread, AMD Ryzen 7 5800X VM, GCC 13.3, `-O3`. Median of nine timed groups
after warmup, with synthetic resident weights. One expert pass includes both
activation quantizations and SiLU. Effective GB/s counts the three packed
matrices once per batch (`3 * H * I * 84 / 256` bytes). AVX-VNNI was unavailable.

| H | I | M | Scalar ms | AVX2 ms | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 1.1899 | 0.1876 | 11.007 | 6.34× |
| 2048 | 1024 | 4 | 2.6470 | 0.4382 | 4.711 | 6.04× |
| 2048 | 1024 | 5 | 3.1301 | 0.5245 | 3.936 | 5.97× |
| 2048 | 1024 | 8 | 4.5958 | 0.8713 | 2.369 | 5.27× |
| 5120 | 2304 | 1 | 6.6538 | 1.0368 | 11.200 | 6.42× |
| 5120 | 2304 | 4 | 14.8363 | 2.3938 | 4.851 | 6.20× |
| 5120 | 2304 | 5 | 17.4871 | 2.8372 | 4.093 | 6.16× |
| 5120 | 2304 | 8 | 25.7627 | 4.5749 | 2.538 | 5.63× |
