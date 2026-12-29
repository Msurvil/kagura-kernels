# fixed-point-q15-dsp

A zero-dependency C++20 static library for deterministic Q15 audio and signal processing. Valid calls allocate no heap memory. The [MIT license](LICENSE) applies.

## Use

Add the repository with `add_subdirectory(fixed-point-q15-dsp)` and link your target with `target_link_libraries(app PRIVATE q15_dsp::q15_dsp)`.

```cpp
#include <q15_dsp.hpp>
#include <array>

int main() {
    using namespace q15_dsp;
    std::array<q15_t, 8> taps;
    taps.fill(4096);  // Eight-sample moving average
    FirState filter(taps);
    std::array<q15_t, 4> block{16384, 0, 0, 0};
    fir_filter_q15(filter, block, block);
    block.fill(0);
    fir_filter_q15(filter, block, block);
    return block[3] == 2048 ? 0 : 1;  // Impulse tail from the first block
}
```

### Numeric and streaming conventions

- Q15 and Q31 represent signed integers divided by 2¹⁵ and 2³¹. Arithmetic saturates. Products and filter outputs round to nearest with ties away from zero. `q15_mac(acc, a, b)` rounds the combined Q15 accumulator and product once. `fp32_to_q15` clips infinities and maps NaN to zero.
- `q15_sin` and `q15_cos` take a 16-bit unsigned phase with 65,536 steps per turn. Linear interpolation over a 257-entry Q23 quarter-wave table measured **1 LSB** peak error for both functions across every phase, including positive full scale.
- `dot_q15_q15` returns an exact signed 64-bit Q30 sum for equal-length inputs. `cross_correlate_q15` writes one such sum per valid lag, in ascending order. A nonempty pattern of length M in N samples requires N − M + 1 outputs and M ≤ N.
- `FirState` copies 1–256 taps. Tap zero multiplies the newest sample. `biquad_iir_q15` uses Direct Form I with Q15 coefficients `{b0, b1, b2, a1, a2}`, unit a0, subtracted feedback and a 64-bit accumulator. Feedback uses the quantized output.
- Use one state per stream. Filters start with zero history, accept arbitrary block sizes and support identical or disjoint, equal-length input and output. Call `reset()` to clear history. Invalid lengths throw `std::invalid_argument`. Dot products beyond 2³³ − 1 terms throw `std::length_error`.
- The optional final `Backend` argument defaults to `Backend::Auto`. `resolve_backend()` reports the CPU and OS selection. Explicit `Backend::AVX2` falls back to `Backend::Scalar` when unavailable. Only the AVX2 translation unit uses the higher ISA. Use `-DQ15_DSP_ENABLE_AVX2=OFF` for scalar-only builds.

## Build and verify

Use CMake 3.21+ with GCC, Clang or MSVC. The following commands use a single-configuration generator on Linux.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_q15_dsp

cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQ15_DSP_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

For Visual Studio use `--config Release` when building and `-C Release` with CTest. The combined ASan and UBSan option supports GCC and Clang.

## Measured performance

AMD Ryzen 7 5800X, Linux x86-64, GCC 13.3, Release `-O3`, single thread. Each entry is the median of seven warmed trials. FIR uses 4,096-sample blocks and moving-average coefficients. A dot sample counts one input pair.

| Kernel | Scalar G samples/s | Scalar ns/sample | AVX2 G samples/s | AVX2 ns/sample |
|---|---:|---:|---:|---:|
| FIR, 32 taps | 0.211 | 4.729 | 1.938 | 0.516 |
| FIR, 128 taps | 0.059 | 16.962 | 0.554 | 1.804 |
| Dot, 32 pairs | 5.610 | 0.178 | 8.238 | 0.121 |
| Dot, 128 pairs | 7.639 | 0.131 | 16.300 | 0.061 |
| Dot, 4,096 pairs | 8.041 | 0.124 | 20.624 | 0.048 |

For FIR tap magnitudes summing to at most 65,535 in raw Q15 units, AVX2 processes 16 outputs together with saturating packing. Larger sums and block tails use widened dot products, which can reduce throughput.
