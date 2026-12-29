# quant-calibration-stats

A standalone MIT-licensed C++20 library for activation and weight calibration.
The library depends only on the standard library. Inputs are finite floats,
and scales, losses and diagnostic accumulators use double precision.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DQCS_BUILD_BENCHMARK=ON
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_quant_calib

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DQCS_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

Use CMake 3.20+ with GCC, Clang or MSVC. For multi-configuration generators
add `--config Release` to the build and `-C Release` to CTest. The sanitizer
option requires GCC or Clang with ASan and UBSan.

Link `qcs::quant_calibration_stats` after `add_subdirectory(quant-calibration-stats)`
or install with `cmake --install build-release --prefix <prefix>` and use
`find_package(quant_calibration_stats CONFIG REQUIRED)`.

## Calibrate and measure

```cpp
#include <quant_calibration_stats.hpp>
#include <vector>

int main() {
    std::vector<float> x{-2, 0, 0.5f, 1, 3};
    qcs::HistogramObserver h;
    h.update(x);
    const auto p99 = qcs::make_symmetric_scale(h.quantile(0.999), qcs::QuantTarget::INT8);
    const auto mse = qcs::solve_mse_scale_symmetric(x, qcs::QuantTarget::INT8);
    std::vector<float> y;
    for (float v : x) y.push_back(static_cast<float>(mse.reconstruct(v)));
    auto report = qcs::compute_quant_error(x, y);
    return p99.scale > 0 && report.sqnr_db > 0 ? 0 : 1;
}
```

- `AbsMaxObserver` tracks count, min, max and absolute maximum per tensor.
  Use `per_channel(C)` or `per_group(C, G)` for complete row-major rows of
  C channels, including a shorter final group. Both observer types support
  repeated `update`, compatible `merge` and `reset`.
- `HistogramObserver` counts magnitudes in 2,048 bins. Bin widths grow in
  powers of two so merges match a single pass. Exact nearest-rank quantiles
  (`0.99`, `0.999`, `0.9999`) retain one float per sample and use a temporary
  copy for selection. `HistogramMode::BinsOnly` bounds storage and supports
  `bin_upper_quantile`, `kl_threshold` and histogram-based symmetric MSE
  search. KL search compares a tail-folded distribution with its in-range
  approximation expanded from 128 buckets by default.
- Symmetric INT8 and INT4 use ±127 and ±7. Affine integer grids use all
  256 or 16 codes. Integers round halfway away from zero in scaled units.
  FP8 uses finite E4M3FN, including subnormals, ties to even and saturation
  at ±448. Affine FP8 uses a representable zero point.
- The symmetric and asymmetric MSE solvers search a scale grid and refine
  the best interval. The affine solver also varies each clipping endpoint.
  Above 16,384 samples the search uses weighted bin means. The offline
  solvers score the chosen scale and full-range alternatives on raw samples
  and try a least-squares refinement. Grid search approximates the optimum.
- `compute_smoothquant_scales` clamps both channel maxima from below before
  computing `s = act^alpha / weight^(1-alpha)`. Divide X columns by s and
  multiply the corresponding W rows by s. The test reduced the activation
  peak from 80 to 3.46 with zero measured change in the matrix product.
- `compute_quant_error` reports MSE, RMSE, maximum absolute error, SQNR in dB
  and cosine similarity. Exact matches give +∞ dB. Zero signal with nonzero
  error gives −∞ dB. Two zero vectors have cosine 1, one zero vector gives 0.

## Measured results

Single-thread GCC 13.3, Linux, `-O3`, 4096 × 4096 matrices, median of five
runs after one warm-up. SmoothQuant counts both input matrices. Its final
row measures 4,096 pairs of channel maxima alone.

| Operation | ms | M elements/s |
|---|---:|---:|
| AbsMax per tensor | 7.954 | 2109.3 |
| AbsMax per channel | 25.454 | 659.1 |
| Histogram exact update | 60.023 | 279.5 |
| Histogram bins-only update | 17.273 | 971.3 |
| MSE symmetric INT8 | 383.572 | 43.7 |
| MSE asymmetric INT4 | 448.459 | 37.4 |
| SmoothQuant including X and W statistics | 50.674 | 662.2 |
| SmoothQuant scales only | 0.089 | 45.8 |

SQNR depends on which observations define the percentile. With 0.1% of
Gaussian samples multiplied by 20, sample P99.9 discards enough spike
energy to hurt INT8. Using P99.9 of row peaks retains more of that energy.
The channel fixture concentrates 20σ impulses in one of two channels at
0.1% of all elements and computes each channel's percentile separately.

| Fixture | Bits | AbsMax dB | MSE dB | P99.9 dB |
|---|---:|---:|---:|---:|
| Samples | 4 | 1.536 | 6.363 | 6.139 |
| Samples | 8 | 16.552 | 19.899 | 6.459 |
| Peaks of 1,000-element rows | 4 | 1.536 | 6.363 | 1.544 |
| Peaks of 1,000-element rows | 8 | 16.552 | 19.899 | 17.436 |
| Per channel | 4 | 5.841 | 8.553 | 6.472 |
| Per channel | 8 | 30.256 | 30.829 | 30.550 |
