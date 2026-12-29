# fp-deterministic-reduce

A standalone MIT-licensed C++20 static library using only the standard library and
platform thread support. The same ordered input produces identical IEEE-754 bits
across worker counts, scheduling orders, and scalar or AVX2/FMA execution.

## Use

Add the repository with `add_subdirectory(fp-deterministic-reduce)` and link
`target_link_libraries(my_app PRIVATE fp_reduce::fp_reduce)`.

```cpp
#include <fp_deterministic_reduce.hpp>
#include <array>

int main() {
    using namespace fp_reduce;
    const std::array row{1e8f, 1.0f, -1e8f};
    const std::array weights{1.0f, 1.0f, 1.0f};
    const Options run{.workers = 4, .backend = Backend::Auto};
    const float sum = pairwise_tree_sum_f32(row, run);  // 1.0f
    const float dot = deterministic_dot_f32(row, weights, run);
    const float scale = reproducible_rms_norm_scale(row, 1e-5f, run);
    return sum == 1.0f && dot == sum && scale > 0 ? 0 : 1;
}
```

Inputs are read-only spans. The default is one worker. The caller participates,
zero workers means one, and the worker count is capped at the number of blocks.
`resolve_backend()` reports the runtime choice. Both `Backend::Auto` and
`Backend::AVX2` fall back to `Backend::Scalar` if CPU or OS support is missing.

## Reproducibility

- `neumaier_sum_f32` and `neumaier_sum_f64` use Kahan–Babuška–Neumaier
  compensation in 1,024-element tiles. Both backends use eight float or four
  double lanes, then merge each sum and its correction in lane order.
- `pairwise_tree_sum_f32` uses four interleaved balanced trees per 64-element
  block and adjacent pairs for a short tail. Workers write indexed block
  results. Adjacent results merge in a fixed tree, carrying odd nodes forward.
  Binary64 addition gives logarithmic rounding depth before the final float cast.
- `deterministic_dot_f32` uses the same tree. Binary32 products are exact in
  binary64, so an explicit FMA rounds at the same pair addition as scalar code.
  `reproducible_rms_norm_scale` computes `1 / sqrt(mean(row²) + epsilon)` in
  binary64 before converting to float.

For batch-invariant logits, reduce each row separately. Rows can be grouped or
scheduled in any order. Preserve the order of elements within each row. Manually
summing separately rounded chunks changes the arithmetic. Reproducibility does
not imply a correctly rounded exact sum for every input.

Use round-to-nearest, ties-to-even with gradual underflow and masked exceptions.
Avoid fast-math, flush-to-zero and global CPU-specific build flags. CMake disables
reassociation and implicit contraction on GCC/Clang and uses `/fp:strict` on MSVC.
Only the SIMD source is built for AVX2/FMA.

Empty inputs return +0. Sums of only negative zeros preserve −0. The first
input NaN retains its sign and payload and is quieted. Opposite infinities and
invalid products produce a quiet NaN. A lone infinity keeps its sign in sums.
Unequal dot lengths or a negative or nonfinite epsilon throw `std::invalid_argument`.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. Set `-DFP_REDUCE_ENABLE_AVX2=OFF` for
a scalar-only build. With multi-configuration generators, select Release via
`--config Release` when building and `-C Release` when testing.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_det_reduce

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_CXX_FLAGS="-O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measured throughput and accuracy

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, `-O3`, AVX2/FMA, one worker.
Each cell gives **GB/s / relative error** against a binary128 reference.
The benchmark takes the median of five passes, each reading 128 MiB by
repeating the same seeded input. These are warm-cache measurements.

| Floats | Naive | Neumaier | Pairwise |
| ---: | ---: | ---: | ---: |
| 4,096 | 6.47 / 1.325e-6 | 30.25 / 2.766e-8 | 58.38 / 2.766e-8 |
| 65,536 | 6.36 / 9.156e-6 | 28.87 / 3.050e-8 | 60.86 / 3.050e-8 |
| 1,048,576 | 6.37 / 6.837e-6 | 27.39 / 1.229e-8 | 55.82 / 1.229e-8 |

The benchmark uses `long double` where binary128 is unavailable and prints
the reference precision. Results depend on hardware and compiler.
