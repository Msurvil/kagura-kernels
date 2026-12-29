# vnni-bf16-f32-weighted-accum

MIT-licensed C++20 library for bulk BF16/FP16 conversion and weighted expert accumulation into FP32. No external dependencies, heap allocations, or intermediate tensors. The AVX2 kernels decode directly into registers and update 32 channels at a time.

## Use

Add this directory with CMake's `add_subdirectory` and link `vnni::weighted_accum`. The caller owns all buffers.

```cpp
#include <vnni/weighted_accum.hpp>
#include <array>
#include <vector>

int main() {
    constexpr vnni::Shape shape{1, 6};
    std::vector<std::uint16_t> experts(6 * vnni::hidden_size, vnni::encode_bf16(2.0f));
    std::array<float, 6> weights{0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.03125f};
    std::vector<float> out(vnni::hidden_size, 1.0f);
    auto status = vnni::accumulate_bf16(shape, experts, weights, out);
    return status == vnni::Status::ok && out[0] == 3.0f ? 0 : 1;
}
```

- `accumulate_bf16`, `accumulate_fp16`, and `accumulate_f32` accept contiguous row-major experts `[M,K,5120]`, FP32 weights `[M,K]`, and FP32 output `[M,5120]`. Use `1 ≤ M ≤ 8` and `6 ≤ K ≤ 8`.
- `bf16_to_f32`, `f32_to_bf16`, `fp16_to_f32`, and `f32_to_fp16` take source and destination spans of equal length, including zero. Both 16-bit formats use native `std::uint16_t` words. Only natural element alignment is required.
- Keep output disjoint from inputs. Shape, length, overlap, and backend errors return a `Status` before any writes. The optional last argument is `Backend::automatic`, `scalar`, `avx2`, or `avx_vnni`. Use `best_backend()` and `available(backend)` to inspect support.

## Arithmetic

For each row and channel, start at +0 and add separately rounded FP32 products in increasing expert order. Add the completed sum to the existing output once per call. FMA contraction is disabled. Accumulated NaNs become `0x7fc00000`. Use round-to-nearest-even, gradual underflow, and masked exceptions for accumulation.

Narrowing always rounds to nearest with ties to even. It preserves signed zero, infinity, and the sign and high payload bits of NaNs, setting the quiet bit. BF16 expansion preserves every bit. FP16 expansion quiets signaling NaNs as F16C does. Hardware conversions can set floating-point exception flags.

Runtime dispatch checks OS support for XMM/YMM state and CPU support for AVX2, F16C, and FMA. With AVX-VNNI (CPUID 7.1 EAX bit 4), FP32 → BF16 uses `vpdpbusd` to add the retained low bit to the rounding bias. Other kernels reuse AVX2. Unsupported hosts use scalar code by default.

## Build and test

Use CMake 3.20+ and a C++20 compiler with AVX-VNNI intrinsics for x86 SIMD. The build supports GCC, Clang, and MSVC 19.44. Set `-DVNNI_ENABLE_SIMD=OFF` for a portable scalar build. The commands use this workspace's `oss-build-slot` scheduler, which can be omitted on other hosts.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DVNNI_BUILD_BENCHMARKS=ON
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/vnni_bench
./build-rel/vnni_bench --all
```

For GCC or Clang sanitizers, configure a separate build with `-DVNNI_SANITIZE=ON`. The 16 CTests cover every 16-bit pattern, both signs at and around every finite rounding boundary, random binary32 inputs, tails, exceptional values, all 24 shapes, repeated calls, dispatch, validation, and a global C++ allocation audit.

## Measured throughput

AMD Ryzen 7 5800X VM, Linux x86-64, GCC 13.3 Release, one thread pinned to CPU 2. Each value is the median of five runs of the default benchmark. Each run checks bitwise agreement and reports the median of nine warmed batches. This host lacks AVX-VNNI.

| Operation | M | K | Scalar GB/s | AVX2 GB/s |
|---|---:|---:|---:|---:|
| FP32 → BF16 | 8 | — | 9.14 | 66.74 |
| BF16 → FP32 | 8 | — | 13.80 | 101.64 |
| FP32 → FP16 | 8 | — | 4.60 | 97.36 |
| FP16 → FP32 | 8 | — | 6.70 | 128.44 |
| BF16 accumulate | 1 | 6 | 6.65 | 77.86 |
| BF16 accumulate | 4 | 7 | 6.33 | 71.56 |
| BF16 accumulate | 8 | 8 | 6.03 | 65.53 |
| FP16 accumulate | 8 | 8 | 2.59 | 83.86 |
| FP32 accumulate | 8 | 8 | 14.85 | 116.10 |

Effective GB/s uses decimal gigabytes and includes cache reuse. Conversion counts six bytes per element. Accumulation counts one read of experts and weights and both a read and a write of the output. Use `--all` to benchmark every supported shape.
