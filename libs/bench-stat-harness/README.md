# bench-stat-harness

A C++20 microbenchmark library and regression CLI with no third-party dependencies.
[MIT licensed](LICENSE).

## Build and run

Use CMake 3.16+ and a C++20 compiler with floating-point `std::from_chars`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_stat_self build/before.json build/after.json
./build/bench_stat_compare build/before.json build/after.json --threshold 3
./build/bench_stat_compare build/before.json build/after.json --json --filter mad
```

The demo intentionally slows one kernel. The comparison command prints Markdown by
default and exits **1** for any regression, **0** otherwise, or **2** on errors.
It matches unique names across reports. Added and removed benchmarks appear separately
and do not trigger a regression. Use `--filter none|percentile|mad|both` on both runs.

With Visual Studio, use `--config Release` when building, `-C Release` with CTest,
and the executables under `build/Release`. For CMake older than 3.20, run CTest
from the build directory without `--test-dir`.

## Benchmark a callable

Link the CMake target `bench_stat` after `add_subdirectory(bench-stat-harness)`.

```cpp
#include <bench_stat/bench_stat.hpp>
#include <cmath>
#include <iostream>

int main() {
    bench_stat::BenchRunner runner;
    double state = 1;
    bench_stat::Report report;
    report.push_back(runner.run("sqrt", [&] {
        state = std::sqrt(state + 2.5);
        return state;
    }));
    std::cout << bench_stat::to_json(report) << '\n';
}
```

The runner consumes return values with `do_not_optimize`. For void callables,
make the work observable or pass its result to that barrier yourself. Use changing
inputs to prevent constant folding. GCC and Clang use inline assembly. MSVC uses
an indirect call through a volatile function pointer with compiler fences.

The runner warms up for at least 5 ms and increases the batch size toward 1 ms.
The last calibration batch determines how many batches fit a 100 ms target,
bounded to 20–500. These are soft targets. Adjust them with `RunnerOptions`.
Each sample is one steady-clock batch duration divided by its iteration count.
Warmup, calibration and statistical analysis are excluded.

`report_from_json` reads the raw `bench-stat/report-v1` data. Each benchmark has
a UTF-8 `name`, positive `iterations_per_sample` and nonempty, finite, nonnegative
`samples_ns`. Cached summaries are ignored. Pass two reports to `compare_reports`,
then use `to_markdown` or `to_json` on the result.

## Statistical conventions

- `summarize` accepts samples in any consistent timing unit. It uses sample
  standard deviation, linear quantiles at `(n-1)p`, raw MAD and IQR.
  A singleton has zero deviation. All-zero timings have zero CV.
- Mean and median intervals are the 2.5th and 97.5th percentiles of 2,000
  paired bootstrap estimates, using a local seeded SplitMix64 generator.
- Filtering defaults to off. Percentile filtering keeps the inclusive p1–p99
  range. The MAD filter keeps values within `3.5 × 1.4826 × MAD` of the median.
  Zero MAD keeps only median values. Combined filtering applies percentiles
  first. An empty result raises an error.
- A row fails when **two-sided p < 0.01 and delta > 3%** by default.
  The Mann–Whitney U normal approximation uses pooled midranks, tie-corrected
  variance and a half-unit continuity correction. For at most 32 pooled samples
  the API also gives an exact permutation p-value based on absolute deviation
  from the expected rank sum. The gate always uses the normal approximation.
- Delta is the median of all candidate-minus-baseline pair differences
  (Hodges–Lehmann), divided by the baseline median, in percent. At zero baseline
  the percentage is undefined and any significant positive shift fails.
  Serial correlation, scheduling and clock changes can affect inference.
  Repeat measurements under comparable conditions.

## Local measurements and checks

GCC 13.3, Linux, `-O3`, five consecutive runs. The median empty-loop cost with
a compiler barrier was **0.241 ns/iteration**. Each column below gives the median
of five run-level results. These numbers depend on the host and compiler.

| Kernel | Before (ns/iteration) | After (ns/iteration) | HL delta | Verdict |
|:---|---:|---:|---:|:---|
| Unchanged square root | 7.937 | 7.935 | −0.04% | PASS 5/5 |
| Weighted sum, 16 to 24 updates | 25.350 | 36.861 | +45.58% | FAIL 5/5 |

All eight CTest groups passed with GCC 13.3 Release, Clang 18.1 Release using
`-DBENCH_STAT_PORTABLE_BARRIER`, and Clang 18.1 ASan/UBSan with leak detection.
Native MSVC was unavailable for testing.

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DBENCH_STAT_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```
