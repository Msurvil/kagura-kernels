# avx-iq3s-moe

Standalone MIT-licensed C++20 kernels for little-endian IQ3_S MoE weights.
One thread processes 1–8 tokens, decoding each weight group once per batch.
The library has no external runtime dependencies beyond the C++ standard library.

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC. For Visual Studio generators,
add `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/bench_iq3s

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ3S_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san --output-on-failure
```

The combined sanitizer option requires GCC or Clang. ISA flags are local to
the SIMD translation units. Auto dispatch checks CPUID and OS YMM state,
preferring AVX-VNNI, then AVX2, then scalar. CMake probes the VEX dot-product
intrinsic before enabling AVX-VNNI. Explicit unavailable backends return
`Status::UnsupportedBackend`. Use `-DIQ3S_SIMD=OFF` for a scalar-only build.

## Use

Link `iq3s::iq3s` via `add_subdirectory`. Keep the weight buffers alive and
unchanged throughout use. For contiguous weight rows, a caller can prepare
an expert as follows.

```cpp
#include <iq3s/iq3s.hpp>

iq3s::ExpertView view(std::span<const std::byte> gate,
                       std::span<const std::byte> up,
                       std::span<const std::byte> down,
                       std::size_t h, std::size_t i) {
    const auto stride = [](std::size_t k) {
        return k / iq3s::QK_K * sizeof(iq3s::BlockIQ3S);
    };
    return {{gate, i, h, stride(h)}, {up, i, h, stride(h)}, {down, h, i, stride(i)}};
}
```

- Both H and I must be positive multiples of 256. Unaligned storage and
  padded byte strides are supported. `expert.valid()` checks shapes and extents.
- Allocate `scratch_bytes(expert, m)` bytes once per concurrent call. Zero
  indicates invalid dimensions or batch size. Keep scratch separate from
  weights and activations. The hot path performs no heap allocation.
- Call `iq3s::forward(expert, input, m, output, scratch)` and check for
  `iq3s::Status::Ok`. Input and output are token-major M × H float spans and
  can coincide. Forward quantizes the input to Q8_K, computes
  `SiLU(gate) * up`, requantizes the result and applies the down projection.
- For one matrix, use `quantize_q8k` with M × (K / 256) caller-owned
  `BlockQ8K` entries, then `gemm`. External Q8_K data must include the 16
  signed sums per block. Keep matrix outputs separate from inputs.
  `gemv_reference` uses FP32 activations and dequantized weights.

Each 110-byte block has an FP16 scale, 64 low index bytes, 8 high-bit bytes,
32 sign bytes and 4 scale bytes. The low nibble comes first. Each 32-weight
group uses `d * (1 + 2 * nibble)`. Use `pack_block` for exact codes or
`quantize_iq3s` for offline nearest-grid fitting. The standard
[codebook data](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)
is credited in [LICENSE](LICENSE).

## Single-thread measurements

AMD Ryzen 7 5800X VM, GCC 13.3, Release `-O3`. Median of seven warmed samples
of the full expert, including activation quantization. Effective decimal GB/s
counts the three packed matrices once per batch, `3 * H * I * 110 / 256` bytes.
The benchmark generates synthetic packed weights and checks output against
scalar for each available backend. VM timing varies between runs.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 9.432 | 0.826 | 3.272 | 11.42× |
| 2048 | 1024 | 4 | 10.769 | 1.164 | 2.323 | 9.25× |
| 2048 | 1024 | 5 | 11.212 | 1.261 | 2.144 | 8.89× |
| 2048 | 1024 | 8 | 12.948 | 1.655 | 1.633 | 7.82× |
| 5120 | 2304 | 1 | 52.785 | 4.559 | 3.335 | 11.58× |
| 5120 | 2304 | 4 | 60.230 | 6.269 | 2.426 | 9.61× |
| 5120 | 2304 | 5 | 57.712 | 5.988 | 2.540 | 9.64× |
| 5120 | 2304 | 8 | 62.677 | 7.629 | 1.993 | 8.22× |

The host lacked AVX-VNNI. CTest runs native parity on capable CPUs and
also tests the VNNI packing and accumulation on AVX2 using an equivalent
four-byte dot product in the test executable.
