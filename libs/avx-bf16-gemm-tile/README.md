# avx-bf16-gemm-tile

Single-threaded, dependency-free C++20 GEMM for CPU prefill. Computes
`C = alpha * op(A) * op(B) + beta * C` with BF16 inputs and FP32 accumulation
and output. Licensed under [MIT](LICENSE).

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_bf16_gemm
./build-release/bench_bf16_gemm --trans-b

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBF16_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

GCC 13 and Clang 18 were tested on x86-64 Linux. MSVC x64 has a separate
`/arch:AVX2` build path and was not tested here. The sanitizer option requires
GCC or Clang. Use `-DBF16_ENABLE_AVX2=OFF` to exercise the portable fallback.

## Use

Link the CMake target `avx_bf16_gemm`. The [public header](include/avx_bf16_gemm.hpp)
defines the API. Allocate scratch once per concurrent call and reuse it.

```cpp
#include <avx_bf16_gemm.hpp>
#include <vector>

using namespace avx_bf16;

int main() {
    // [1, 2] times [3, 4] transposed
    const std::uint16_t a[]{0x3f80, 0x4000}, b[]{0x4040, 0x4080};
    float c;
    std::vector<std::byte> scratch(gemm_bf16_scratch_bytes());
    auto status = gemm_bf16(1, 1, 2, 1.0f, a, 2, b, 2, 0.0f, &c, 1,
                            scratch.data(), scratch.size(), false, true);
    return status == Status::Success && c == 11.0f ? 0 : 1;
}
```

- Store BF16 as the high 16 bits of IEEE binary32. Row strides count elements.
  A is M×K or K×M with `trans_a`. B is K×N or N×K with `trans_b`. C is M×N.
- The final optional argument defaults to `Backend::Auto`. CPUID and XGETBV
  check AVX2, FMA and OS vector state before entering the optimized code.
  Forcing `Backend::AVX2` on an unsupported system returns `UnsupportedBackend`
  for a nonempty product. `Backend::Scalar` needs no scratch.
- Zero M or N is a no-op. Zero K or alpha skips both inputs and scratch.
  Zero beta skips the initial values of C. GEMM performs no heap allocation.

## Blocking and arithmetic

The AVX2 path packs A and B into K×6 and K×16 micro-panels within
**MC×KC×NC = 144×288×256** blocks. Twelve YMM accumulators hold a 6×16 tile.
Zero-padded panels and a small stack tile handle edges. Both backends accumulate
FP32 fused multiply-adds in increasing K order, then apply alpha and beta once.

Scratch takes **230,463 bytes** including alignment slack. With zero beta, C
holds partial sums and each B panel is reused across all M blocks. With nonzero
beta, the N block shrinks to 128 so the second half of B's scratch can hold
FP32 sums while preserving the original C.

## Measured prefill performance

AMD Ryzen 7 5800X VM, GCC 13.3 `-O3`, one thread, alpha 1 and beta 0.
Median of three calls after one warmup, including packing and excluding setup.
GFLOP/s counts 2MNK operations. All outputs matched bit for bit.

| M×N×K | B storage | Scalar ms | Scalar GFLOP/s | AVX2 ms | AVX2 GFLOP/s |
|---|---|---:|---:|---:|---:|
| 64×4096×4096 | K×N | 2646.620 | 0.81 | 27.381 | 78.43 |
| 256×2048×2048 | K×N | 2834.091 | 0.76 | 24.086 | 89.16 |
| 64×4096×4096 | N×K | 2241.180 | 0.96 | 30.568 | 70.25 |
| 256×2048×2048 | N×K | 2241.628 | 0.96 | 24.791 | 86.62 |

The scalar baseline is a naive i-j-k loop using `std::fma`. Storing B as N×K
(`--trans-b`) makes its inner reads contiguous. Timings depend on CPU, compiler,
system math library and cache behavior.
