# avx-q4k-moe

Standalone MIT-licensed C++20 kernels for one gated MoE expert on 1–8 tokens.
The library reads standard little-endian Q4_K weights in place. It quantizes the
input once for both gate and up, then quantizes `SiLU(gate) * up` for down.
Each SIMD kernel shares the unpacked weights across the batch. Calls are
single-threaded and use caller-owned scratch.

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC and a C++20 standard library.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_q4k

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQ4K_SANITIZE=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j2 --output-on-failure
```

The sanitizer option uses GCC or Clang. For Visual Studio, configure with
`-A x64`, build with `--config Release`, run CTest with `-C Release` and use
`build/Release/bench_q4k.exe`.

On x86-64, `Backend::Auto` checks CPUID and OS support for YMM state, then
selects AVX-VNNI, AVX2 or Scalar in that order. The two SIMD translation units
have separate compiler flags. AVX-VNNI requires compiler support for the VEX
intrinsics. Use `-DQ4K_ENABLE_SIMD=OFF` for a scalar-only build. A forced
unavailable backend returns `Status::UnsupportedBackend`.

## Use

Link the CMake target `avx-q4k-moe`. This example uses zero-filled weights.
For inference, point the views at existing arrays of `BlockQ4K` and reuse
the scratch buffer across calls. Both FP32 buffers are token-major.

```cpp
#include <avx_q4k_moe.hpp>
#include <vector>
using namespace avx_q4k_moe;

int main() {
    constexpr std::size_t H = 2048, I = 1024, M = 4;
    constexpr auto blocks = H * I / QK_K;
    std::vector<BlockQ4K> gate(blocks), up(blocks), down(blocks);
    const ExpertView expert{H, I,
        {gate.data(), gate.size(), H / QK_K},
        {up.data(),   up.size(),   H / QK_K},
        {down.data(), down.size(), I / QK_K}};
    std::vector<std::byte> scratch(scratch_bytes(H, I, M));
    std::vector<float> x(M * H), y(M * H);
    return forward(expert, M, x, y, scratch) == Status::Ok ? 0 : 1;
}
```

- H and I must be positive multiples of 256. Gate and up are I × H, down is
  H × I. Each `MatrixView` takes a pointer, accessible block count and row
  stride **in blocks**. Row padding is allowed. Keep the arrays alive and
  immutable for the duration of each call.
- `forward` validates the view, sizes and backend before writing. It allocates
  no heap memory. Input and output may coincide. Give concurrent calls
  separate, disjoint scratch buffers. Any scratch byte alignment works.
- Each 144-byte block holds two FP16 factors, 12 packed bytes of 6-bit scales
  and mins, and 128 nibble pairs. For group g of 32, the decoded weight is
  `d * scale[g] * q - dmin * min[g]`. Low and high nibbles address the first
  and second halves of each 64-weight chunk.
- `quantize_q4k` generates fixtures. `dequantize_q4k` and `gemv_reference`
  provide an FP32 oracle. For individual projections, use `quantize_q8k`
  with caller-owned `BlockQ8K` storage, then `matmul_q8k`. Use finite inputs
  and the default round-to-nearest floating-point mode.

## Measured full forward pass

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, Release `-O3`, one thread. Each
entry is the median of seven warm samples including both activation
quantizations and SiLU. The scalar baseline uses packed Q4_K × Q8_K.
Effective GB/s counts each weight matrix once per batch,
`3 * H * I * 144 / 256 / (ms * 1e6)`. Cache reuse affects these measurements.
This host lacks AVX-VNNI. The benchmark times every available backend.

| H | I | M | Scalar ms/expert | Scalar GB/s | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 1.1446 | 3.09 | 0.2285 | 15.49 | 5.01× |
| 2048 | 1024 | 4 | 4.1838 | 0.85 | 0.4296 | 8.24 | 9.74× |
| 2048 | 1024 | 5 | 5.2066 | 0.68 | 0.5214 | 6.79 | 9.99× |
| 2048 | 1024 | 8 | 8.2404 | 0.43 | 0.7295 | 4.85 | 11.30× |
| 5120 | 2304 | 1 | 6.2001 | 3.21 | 1.2263 | 16.23 | 5.06× |
| 5120 | 2304 | 4 | 20.5265 | 0.97 | 2.0664 | 9.63 | 9.93× |
| 5120 | 2304 | 5 | 25.0083 | 0.80 | 2.4884 | 8.00 | 10.05× |
| 5120 | 2304 | 8 | 39.6186 | 0.50 | 3.4640 | 5.75 | 11.44× |
