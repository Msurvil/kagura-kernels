# avx-iq3xxs-moe

Standalone MIT-licensed C++20 kernels for one routed MoE expert and 1–8 tokens.
`forward` computes `down(SiLU(gate(x)) * up(x))` with Q8_K activations.
Each kernel decodes a group of 32 weights once for all tokens. Runtime dispatch
selects AVX-VNNI, AVX2 or scalar. AVX-VNNI uses VEX `VPDPWSSD` to apply
sub-block scales and accumulate signed pair sums.

## Build and test

Use CMake 3.20+ and a C++20 compiler. No third-party dependencies are required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release -j2 --output-on-failure
./build/bench_iq3xxs
```

For multi-config MSVC builds, run `build/Release/bench_iq3xxs.exe`. CMake probes
compiler support for each x86 backend and applies ISA flags only to that source
file. Use `-DIQ3XXS_SIMD=OFF` for a scalar build. For ASan and UBSan with GCC or Clang run

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ3XXS_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

## Use an expert

Link `iq3xxs::iq3xxs` after `add_subdirectory`. Allocate scratch once per
concurrent call and reuse it. The library does no heap allocation during inference.

```cpp
#include <iq3xxs/iq3xxs.hpp>
#include <vector>

bool example(const void* gate, const void* up, const void* down,
             std::span<const float> x, std::span<float> y) {
    const iq3xxs::ExpertView expert{gate, up, down, 2048, 1024};
    constexpr std::size_t m = 4;
    std::vector<std::byte> scratch(iq3xxs::scratch_bytes(expert, m));
    return iq3xxs::forward(expert, m, x, y, scratch);
}
```

- `gate` and `up` have shape `[I,H]`, `down` has `[H,I]`. Both dimensions must be positive multiples of 256. Input and output are disjoint, token-major `[M,H]` FP32 spans.
- Views borrow raw, possibly unaligned, row-major weights. Optional `gate_stride`, `up_stride`, `down_stride` are bytes between rows. Zero means tightly packed. Keep each mapping readable for at least `(rows-1)*stride + cols/256*98` bytes using the effective stride. The view can check arithmetic and strides but cannot infer mapping lengths.
- `scratch_bytes` includes alignment padding and returns zero on invalid input. `forward` returns false for invalid views, short spans, failed activation quantization or an unavailable explicit backend. `available` and `best_backend` expose dispatch status.
- `quantize_iq3xxs` fits one block offline. Each 98-byte block contains an FP16 scale, 64 grid indices and eight little-endian words with four 7-bit even-parity sign indices and a high scale nibble `ls`. Each group uses `d * (2*ls+1)/4`. The standard grid data is credited in [LICENSE](LICENSE).
- `gemv_reference` dequantizes weights and accumulates in FP32. `gemv` takes `M*cols/256` caller-owned `BlockQ8K` blocks from `quantize_q8_k`. Both write `[M,rows]` results.

## Measured performance

AMD Ryzen 7 5800X VM, GCC 13.3 `-O3`, single thread. Each entry is the median
of seven full forward passes after one warmup on deterministic synthetic weights.
Effective GB/s counts `3*H*I*98/256` packed bytes once per batch. Timing includes
both activation quantizations and SiLU. The host lacked AVX-VNNI, so only
scalar and AVX2 were timed.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1024 | 1 | 8.588 | 0.576 | 4.179 | 14.90× |
| 2048 | 1024 | 4 | 9.868 | 0.947 | 2.544 | 10.42× |
| 2048 | 1024 | 5 | 10.411 | 1.059 | 2.273 | 9.83× |
| 2048 | 1024 | 8 | 11.787 | 1.544 | 1.560 | 7.63× |
| 5120 | 2304 | 1 | 46.472 | 3.247 | 4.173 | 14.31× |
| 5120 | 2304 | 4 | 55.670 | 5.214 | 2.598 | 10.68× |
| 5120 | 2304 | 5 | 58.677 | 5.705 | 2.374 | 10.28× |
| 5120 | 2304 | 8 | 66.712 | 8.484 | 1.597 | 7.86× |

Scalar and AVX2 outputs matched exactly for M=1–8 in CTest. On the synthetic
experts the largest relative L2 error against the FP32 activation oracle was
1.83% or less. Tests run VNNI parity automatically on supporting systems.
