# avx-iq2xs-moe

A dependency-free C++20 library for single-threaded IQ2_XS matrix products and
gated MoE experts. Batches of 1–8 tokens share each decoded weight group.
Runtime dispatch uses CPUID and OS vector-state support to select AVX-VNNI,
AVX2 or scalar. ISA flags apply only to the corresponding kernel source.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_iq2xs

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ2XS_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-san -j2 --output-on-failure
```

Use CMake 3.20+ with GCC, Clang or MSVC. For multi-config generators add
`--config Release` to the build and `-C Release` to CTest. Combined ASan and
UBSan require GCC or Clang. CMake probes the AVX-VNNI intrinsic. Configure
`-DIQ2XS_SIMD=OFF` for a scalar-only library.

## Using an expert

Add the project with `add_subdirectory` and link `avx_iq2xs::moe`. The example
wraps three tightly packed byte spans. Use the actual row stride in bytes for
padded storage. Allocate the workspace once and reuse it across calls.

```cpp
#include <avx_iq2xs/iq2xs.hpp>
#include <vector>

using namespace avx_iq2xs;

Status run(std::span<const std::byte> gate, std::span<const std::byte> up,
           std::span<const std::byte> down, std::size_t h, std::size_t i,
           std::span<const float> x, std::span<float> y, std::size_t m) {
    const auto stride = [](std::size_t cols) {
        return cols / QK_K * sizeof(BlockIQ2XS);
    };
    const ExpertView expert{{gate, i, h, stride(h)}, {up, i, h, stride(h)},
                            {down, h, i, stride(i)}};
    const auto bytes = scratch_bytes(expert, m);
    if (!bytes) return Status::InvalidShape;
    std::vector<std::byte> scratch(bytes);
    return forward(expert, x, y, m, scratch);
}
```

- Both H and I must be positive multiples of 256. Views borrow little-endian
  row-major weights, including unaligned data. Keep their backing storage alive.
  The required extent is `(rows - 1) * stride_bytes + cols / 256 * 74`.
- Input and output each contain M × H contiguous, token-major floats. Use finite
  values and separate buffers. Each concurrent call needs its own scratch.
  The library performs no heap allocation in `forward` or `gemv`.
- Forward computes `down(SiLU(gate(x)) * up(x))`. Gate and up share the same
  Q8_K input. The product is quantized into the reused workspace for down.
- For individual matrices, call `quantize_q8_k` with M × K / 256 caller-owned
  `BlockQ8K` objects, then `gemv`. External Q8_K blocks must include the sums
  of each group of 16 codes. A forced unavailable backend returns
  `Status::UnsupportedBackend`. `gemv_reference` takes FP32 input directly.

## Format

Each 74-byte block stores an FP16 scale, 32 little-endian codes and eight scale
bytes. Each code selects eight magnitudes with its low nine bits and an
even-parity sign mask with its upper seven. Each pair of codes uses one scale
nibble, low nibble first, with multiplier `fp16(d) * (0.5 + nibble) / 4`.
`quantize_iq2xs` is an offline search encoder. `dequantize` and
`gemv_reference` provide the FP32 oracle.

## Measured full forward

AMD Ryzen 7 5800X virtualized host, GCC 13.3, Release `-O3`. Each entry is the
median of seven single-threaded calls after one warm-up, including both Q8_K
conversions and SiLU. The benchmark checks exact scalar parity before timing.
Effective GB/s counts the packed weights once per batch, using
`3 * H * I * 74 / 256` bytes. It measures logical throughput, including cache hits.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 5.991 | 0.495 | 3.674 | 12.10× |
| 2048 | 1024 | 4 | 12.622 | 0.859 | 2.116 | 14.69× |
| 2048 | 1024 | 5 | 14.180 | 0.975 | 1.865 | 14.54× |
| 2048 | 1024 | 8 | 21.141 | 1.378 | 1.320 | 15.34× |
| 5120 | 2304 | 1 | 33.105 | 2.702 | 3.785 | 12.25× |
| 5120 | 2304 | 4 | 70.148 | 4.642 | 2.204 | 15.11× |
| 5120 | 2304 | 5 | 81.010 | 4.663 | 2.194 | 17.37× |
| 5120 | 2304 | 8 | 94.405 | 5.913 | 1.730 | 15.97× |

GCC 13 and Clang 18 compiled both SIMD paths. This host lacks AVX-VNNI,
so native timings and parity checks cover scalar and AVX2. CTest and the
benchmark exercise AVX-VNNI automatically on supported systems. MSVC was
not tested here.

MIT licensed. The [IQ2_XS grid](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-common.h)
is MIT-licensed format data from GGML. See [LICENSE](LICENSE).
