# quant-mxfp4-opt-encoder

A standalone C++20 library for OCP MXFP4. Encode or decode FP32 and FP64 spans
with scalar or runtime-selected AVX2 kernels. Calls use caller-owned buffers,
allocate no heap memory and share no mutable random state. MIT licensed.

## Build and verify

Use CMake 3.20 or newer and a C++20 compiler. The commands below use the
workspace build scheduler. On a standalone checkout, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/mxfp4_enc_bench
./build-rel/mxfp4_enc_bench --scalar

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMXFP4_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration generators, select `--config Release` on the build
and `-C Release` on CTest. The combined sanitizer option uses GCC or Clang.
Use `-DMXFP4_ENABLE_AVX2=OFF` for a scalar-only library.

## Using the library

Link the CMake target `mxfp4` and include `<mxfp4/mxfp4.hpp>`.

```cpp
#include <mxfp4/mxfp4.hpp>
#include <array>

int main() {
    std::array<float, 32> input{}, output{};
    input.fill(0.25f);
    input[0] = -4.0f;
    std::array<mxfp4::Block, 1> blocks{};
    mxfp4::Options opts{mxfp4::Mode::MseOptimal};
    if (!mxfp4::encode(input, blocks, opts)) return 1;
    if (!mxfp4::decode(blocks, output)) return 1;
    return 0;
}
```

Pass disjoint spans with exactly 32 values per block. Empty spans are valid.
Only `ImportanceWeighted` takes a fourth argument, a span of finite,
nonnegative weights matching the input length and type. Invalid lengths,
weights, modes or unavailable backends return `false` before writing.
`Backend::Auto` uses AVX2 when available. `Backend::Scalar` and `Backend::Avx2`
force a path. Keep IEEE rounding and gradual underflow enabled.

## Format and rounding

Each 17-byte block starts with E8M0 byte `s`, followed by 16 bytes with the
earlier element of each pair in the low nibble. The value is
`(-1)^sign × magnitude × 2^(s-127)`. Bit 3 holds the sign, including negative
zero. Bits 0–2 select `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. Nearest rounding breaks
ties toward the even code.

| Mode | Scale and rounding |
| --- | --- |
| `AbsMax` (default) | Use `e = ceil(log2(max(abs(x)) / 6))`, clamped to [−127, 127]. |
| `MseOptimal` | Minimize squared error over the valid members of `e, e−1, e+1`. |
| `ImportanceWeighted` | Search the same candidates for the minimum `Σ wᵢ(xᵢ−qᵢ)²`. |
| `StochasticRounding` | Use the AbsMax scale and sample adjacent codes with SplitMix64. |

Searches compare FP64 error differences and retain the first scale on a tie.
For the example above, halving the scale represents all 31 quarter values
exactly at the cost of rounding −4 to −3. Giving the outlier weight 4 and
each other value weight 1 keeps the original scale instead.

For adjacent magnitudes `L ≤ |x| ≤ H`, choose `H` with probability
`p = (|x|−L)/(H−L)` and restore the sign. With uniform draws,
`E[|q|] = L + p(H−L) = |x|`, so `E[q] = x`. Exact levels stay fixed.
Set `Options::seed` and use the global block offset as `first_block` for
reproducible batches. Change the seed or offset for fresh trials.

All-zero blocks use `s = 127`. A NaN or infinity produces `s = 255` with a
zero payload and decodes to 32 quiet NaNs. Finite magnitudes above
`6 × 2^127` saturate. The expectation applies before output conversion and
within the representable range. Decode to FP64 to avoid overflow to infinity
at the top of the FP32 range.

## Measurements

Single-threaded Release run on a Ryzen 7 5800X, Linux x86-64, GCC 13.3.
The benchmark uses a 5120 × 2304 FP32 matrix with a synthetic power-law
tail, power-of-two weights and seed 20261229. Times are medians of five
passes after one warm-up. GB/s counts only the 47,185,920 FP32 bytes per
pass. Quality is computed from the decoded matrix outside the timed region.

| Mode | AVX2 encode ms | Encode GB/s | Decode GB/s | Scalar encode GB/s | SQNR dB | Weighted SQNR dB | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AbsMax | 7.595 | 6.213 | 18.923 | 1.075 | 17.4656 | 17.4326 | 0.9912932 |
| MseOptimal | 33.929 | 1.391 | 19.097 | 0.183 | 18.4608 | 18.4384 | 0.9928804 |
| ImportanceWeighted | 41.985 | 1.124 | 18.680 | 0.199 | 17.6984 | 18.8296 | 0.9914822 |
| StochasticRounding | 72.767 | 0.648 | 18.845 | 0.564 | 14.3697 | 14.3368 | 0.9821903 |

MSE search gained 0.9952 dB over AbsMax on this matrix. The eight CTests
also cover code and scale boundaries, independent search results, strict
SQNR improvement on two Student t distributions, buffer validation, bitwise
parity, batch reproducibility and zero C++ heap allocations. In 100,000
trials per stochastic input, the largest observed deviation from the target
mean was 2.064 standard errors across 28 signed inputs in each precision.
