# ssm-conv1d-scan-simd

MIT-licensed C++20 kernels for depthwise causal convolution, recurrent SSMs
and multi-head gated delta. The static library uses only the standard library
and compiler intrinsics. All hot paths use caller-owned buffers and fixed-size
local storage, with no heap allocation.

## Build and test

Use CMake 3.20+ and a C++20 compiler. For a multi-config generator such as
Visual Studio, add `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_ssm_scan

# GCC or Clang with ASan and UBSan
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSSM_SCAN_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

## Use

Add the project with `add_subdirectory(ssm-conv1d-scan-simd)` and link
`target_link_libraries(app PRIVATE ssm_scan::ssm_scan)`. The
[public header](include/ssm_scan.hpp) defines all layouts and options.

```cpp
#include <ssm_scan.hpp>
#include <array>

int main() {
    using namespace ssm_scan;
    std::array<float, 6> taps{1, 1, 2, 2, 3, 3};
    std::array<float, 4> history{}, saved{}, x{1, 2, 3, 4}, y{};
    Conv1d conv{2, 3, taps};
    if (!snapshot_state(history, saved)) return 1;
    if (!conv1d_prefill_chunk(conv, history, x, y)) return 1;
    if (y != std::array<float, 4>{3, 6, 11, 16}) return 1;
    return restore_state(history, saved) ? 0 : 1;
}
```

Buffers are contiguous row-major FP32 spans with no extra alignment or padding.
Zero-initialize state for a new sequence. Keep writable spans separate from all
other buffers, except that convolution accepts identical input and output spans.
`copy_state`, `snapshot_state` and `restore_state` support overlapping spans.

- `conv1d_decode_step` consumes one token. `conv1d_prefill_chunk` infers 1–256
  tokens from the input length. The K taps (3, 4 or 8) run oldest to newest.
  State holds the last K−1 **raw** tokens. Bias and fused SiLU are optional.
- `ssm_recurrence_step` applies `h = decay * h + x * B` per channel and
  returns `dot(C, h) + D * x`. Rows have 16, 64 or 128 state elements.
- `gated_delta_step` scales each head by alpha, predicts `Sᵀk`, adds
  `k [beta (v − Sᵀk)]ᵀ` and reads `Sᵀq`. Optional L2 normalization leaves
  zero vectors unchanged. FP64 fused multiply-adds accumulate in key order.
  The updated state and readout round independently to FP32.

Each step returns `false` without writing on invalid sizes or unavailable
backends. The optional final argument defaults to `Backend::Auto`. A cached
CPUID and OS feature check selects `Backend::AVX2` with FMA or `Backend::Scalar`.
Only the AVX2 translation unit uses SIMD target flags. Pass
`-DSSM_SCAN_ENABLE_AVX2=OFF` for a scalar-only build.

## Measurements

AMD Ryzen 7 5800X, Linux x86-64, GCC 13.3, Release `-O3`, single thread.
The benchmark reports the median of nine warmed batches. Effective state
bandwidth counts one logical read and write of the state per call, including
one pair per prefill chunk. It excludes weights, token I/O and internal passes.

| Kernel | Scalar µs/token | Scalar GB/s | AVX2+FMA µs/token | AVX2+FMA GB/s |
|---|---:|---:|---:|---:|
| Decode 4096 × 4 | 10.780 | 9.119 | 2.304 | 42.660 |
| Decode 4096 × 4 with SiLU | 24.684 | 3.983 | 5.273 | 18.644 |
| Prefill 4096 × 4, 64 tokens | 3.048 | 0.504 | 1.859 | 0.826 |
| SSM 4096 × 64 | 197.297 | 10.629 | 38.767 | 54.097 |
| Gated delta 32 × 128 × 128 with L2 | 3467.734 | 1.210 | 145.736 | 28.780 |

On this run the maximum absolute errors across test comparisons were
9.54e-7 for convolution and 2.86e-6 for SSM. Chunked and single-step
convolution matched bitwise within each backend. Gated delta matched the
FP64 matrix oracle bitwise after rounding to FP32.
