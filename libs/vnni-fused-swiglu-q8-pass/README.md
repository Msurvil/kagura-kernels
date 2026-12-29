# vnni-fused-swiglu-q8-pass

A standalone MIT C++20 library for the handoff between two MoE projections.
Each call to `fused` reads two row-major FP32 matrices and produces Q8 blocks
ready for signed or unsigned dot products. It skips the intermediate activation
matrix, saving one FP32 store and load per value (8 logical bytes). Actual DRAM
traffic depends on caching. No VNNI instructions or external dependencies are required.

## Use

Build for x86-64 with AVX2 and FMA. Link `swiglu_q8::swiglu_q8` after
`add_subdirectory`. The caller provides all buffers. For example, for one row
of 2304 features, the following quantizes 72 blocks.

```cpp
#include <array>
#include <swiglu_q8/swiglu_q8.hpp>

namespace sq = swiglu_q8;

bool project(const std::array<float, 2304>& gate, const std::array<float, 2304>& up,
             std::array<sq::Block, 72>& output) {
    return sq::fused({1, 2304, gate, up}, output, sq::Precision::bf16);
}
```

- Pass 1–8 rows and a positive width divisible by 32. Each input needs at least
  `rows * width` floats and output needs `rows * width / 32` blocks. No extra
  SIMD alignment is required. Inputs may alias each other. Invalid shapes,
  short buffers and overlapping writes return `false` before any output changes.
- `reference(batch, output, precision)` uses scalar FP64 `std::exp` and FP32
  quantization. `unfused(batch, output, scratch, precision)` runs the same vector
  math as `fused` in two passes with `rows * width` floats of scratch.
  All three default to `Precision::fp32` and allocate no heap memory.
- Use round-to-nearest-even with gradual underflow. Leave fast math, flush-to-zero
  and denormals-are-zero disabled. The kernel assumes AVX2 and FMA at runtime.

## Numerical contract

The vector path reduces the exponent by a multiple of ln(2) and evaluates a
degree-12 polynomial with FMA. It computes `SiLU(gate) * up` in FP64, converts
once to FP32, then optionally rounds the FP32 bits to BF16 with ties to even.
A nonfinite input contributes zero. Overflow saturates to the largest finite
magnitude in the selected precision.

Each 72-byte block stores an FP32 step `d = max(abs(values)) / 127` and
32 signed codes `qs = clamp(round_even(values / d), -127, 127)`.
If a nonzero peak yields a zero step, the kernel uses the smallest positive FP32 subnormal.
Zero blocks have zero scale and signed codes. Each `uq[i] = qs[i] + 128`.
The two signed 16-bit `bsums` sum `qs[0..15]` and `qs[16..31]` respectively.

## Build and verify

Use CMake 3.20 or later. The commands below use the workspace build wrapper.
On a standalone machine, omit `oss-build-slot`. For MSVC 19.44 use the x64
generator, add `--config Release` to the build and `-C Release` to CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/fused_swiglu_q8_bench
./build-rel/fused_swiglu_q8_bench --stream

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSWIGLU_Q8_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

All eight tests passed on Linux with GCC 13.3 and Clang 18.1 Release and with
Clang ASan+UBSan. The GCC sweep measured maximum relative errors of
`4.44e-16` for exp and `6.66e-16` for SiLU. Across 4,202,496 values the minimum
block cosine was 1.000000000000, maximum code error was 0 LSB, and every
half-block sum matched the reference. The tests enforce cosine ≥ 0.9999,
code error ≤ 1 LSB and exact sums. These are sampled results.

## Measurements

Linux VM reporting a Ryzen 7 5800X, GCC 13.3 Release, one thread pinned to CPU 2.
Each method uses the median of nine timed samples with rotating execution order
and fixed-seed inputs. Reuse repeats one batch. Stream walks at least 64 MiB of
input pairs with distinct output and scratch regions. Effective GB/s counts
the same 256 input bytes and 72 output bytes per block for every method.

The table shows medians across the 12 combinations of M = 1, 4, 5, 8 and
I = 2304, 4096, 8192. Ratios divide baseline time by fused time, with the full
range in parentheses. Above 1 means fused was faster.

| Workload | Precision | Fused GB/s | Unfused / fused | Scalar / fused |
|---|---|---:|---:|---:|
| Reuse | FP32 | 4.940 | 0.865 (0.845–0.879) | 5.066 (4.492–6.061) |
| Reuse | BF16 | 5.950 | 0.978 (0.967–0.987) | 9.455 (4.849–10.360) |
| Stream | FP32 | 5.945 | 0.856 (0.786–0.888) | 6.019 (5.879–6.232) |
| Stream | BF16 | 5.775 | 1.017 (0.935–1.487) | 10.380 (7.967–14.299) |

For M = 5 with batch reuse, times are in microseconds per token (one row).

| Precision | I | Fused | Unfused | Scalar | Fused GB/s |
|---|---:|---:|---:|---:|---:|
| FP32 | 2304 | 4.776 | 4.059 | 22.302 | 4.94 |
| FP32 | 4096 | 8.491 | 7.428 | 45.235 | 4.94 |
| FP32 | 8192 | 13.809 | 11.668 | 83.608 | 6.08 |
| BF16 | 2304 | 3.964 | 3.834 | 30.186 | 5.96 |
| BF16 | 4096 | 7.048 | 6.949 | 69.503 | 5.96 |
| BF16 | 8192 | 14.289 | 13.965 | 146.388 | 5.88 |

Fusion removed scratch traffic and beat scalar in all runs. Unfused AVX2 won
all reuse cases and all streaming FP32 cases. Streaming BF16 was close in
most shapes, with substantial variation at I = 8192. These measurements do
not establish a general latency advantage over two-pass AVX2.
