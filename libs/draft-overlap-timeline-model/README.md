# draft-overlap-timeline-model

A dependency-free C++20 library for estimating the critical path of a speculative draft layer. It models concurrent GPU cache hits and CPU misses using configurable times in microseconds. No GPU or specific CPU instruction set is required. Licensed under the existing [MIT license](LICENSE).

**With the defaults and eight experts, five GPU hits hide up to three CPU misses in a layer.** For independent routing, the expected CPU delay falls to 1% of GPU time at a hit probability of **84.14%**. Complete hiding across all possible layers requires **100%** hits.

## Model

For `K` active experts, let `m` be CPU misses and `g = K - m` GPU hits. Both branches start together. A branch with zero experts costs zero, including all fixed overhead. For nonempty branches,

```text
G(g) = gpu_launch + wddm_launch + g * gpu_per_hit + wddm_sync
C(m) = doorbell + m * vnni_per_miss / cpu_threads + h2d_setup + m * h2d_per_miss
serial = G + C       overlap = max(G, C)       exposed_cpu = max(C - G, 0)
```

The defaults use a 3 µs GPU launch, 2 µs per hit, zero WDDM delays, a 1 µs doorbell, 24 µs of single-thread VNNI work per miss, eight threads and a 1.5 µs H2D merge setup plus 0.5 µs per miss. These illustrative inputs assume ideal CPU scaling, concurrent H2D transfers and GPU work, and a WDDM completion wait on the GPU branch. Replace them with measured costs for a specific system. The model excludes inter-layer pipelining and shared-resource contention.

Independent hits with probability `h` give `P(m) = choose(K,m) (1-h)^m h^(K-m)`. The library normalizes adjacent probability ratios starting at the mode. It also accepts empirical counts for correlated routing. Reported times are probability-weighted means over splits. Speedup is `E[serial] / E[overlap]`, defined as 1 for an idle layer.

## Reading the frontier

- **Per layer**, `min_gpu_hits` is the first integer split with `C <= G`. An empirical distribution hides all CPU work exactly when every observed split meets that bound.
- **Strictly**, `E[overlap] = E[G] + E[exposed_cpu]`. If an all-miss layer has positive cost, it exposes CPU work with probability `(1-h)^K` for every `h < 1`. Thus `strict_hit_rate` is 1, or 0 when even the all-miss split costs nothing. The support check survives floating-point underflow.
- **In expectation**, `balance_hit_rate` solves `E[C] <= E[G]`. Some layers can still stall at that point. The practical `tolerance_hit_rate` solves `E[exposed_cpu] <= tolerance * E[G]`, with 0.01 as the default. Both inequalities are monotone in `h`. Bisection on the exact binomial sums finds the first qualifying rate to floating-point precision.

At `K = 8` and `h = 0.8`, the following predictions show why the absolute makespan matters. A longer WDDM wait can hide more CPU work while increasing total latency.

| Threads | WDDM launch / sync (µs) | Min hits | 1% threshold | Overlap (µs) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 / 0 | 8 | 99.77% | 44.468 | 1.284× |
| 4 | 0 / 0 | 7 | 93.14% | 18.353 | 1.541× |
| 8 | 0 / 0 | 5 | 84.14% | 16.174 | 1.452× |
| 16 | 0 / 0 | 4 | 73.50% | 15.842 | 1.331× |
| 8 | 0 / 4 | 5 | 78.52% | 19.949 | 1.378× |
| 8 | 8 / 0 | 4 | 70.61% | 23.838 | 1.321× |
| 8 | 8 / 4 | 3 | 61.02% | 27.806 | 1.276× |

## Use the library

Link the CMake target `draft_overlap`. The core API uses fixed storage for 0 through 64 active experts and performs no heap allocations on valid inputs. Rates and relative tolerances must lie in [0, 1]. Costs must be finite and nonnegative, and the thread count must be positive.

```cpp
#include <draft_overlap/model.hpp>
#include <array>
#include <cstdint>
#include <iostream>

int main() {
    draft_overlap::Costs costs;
    costs.cpu_threads = 8;
    const draft_overlap::LayerModel model(8, costs);
    const auto split = model.layer(3);  // index by CPU misses
    const auto exact = model.binomial(0.8);
    const auto limit = model.frontier(0.01);
    const auto trace = draft_overlap::MissDistribution::simulate(8, 0.8, 100'000, 42);
    const auto sampled = model.evaluate(trace);

    // Counts from zero through eight misses, including empty bins.
    const std::array<std::uint64_t, 9> counts{10, 30, 40, 20, 0, 0, 0, 0, 0};
    const auto measured = model.evaluate(draft_overlap::MissDistribution::empirical(counts));
    std::cout << "Hits in this split = " << split.k_gpu
              << ", minimum hits = " << limit.min_gpu_hits
              << ", practical threshold = " << limit.tolerance_hit_rate << '\n'
              << "Exact mean (us) = " << exact.overlap_us
              << ", trace mean (us) = " << sampled.overlap_us
              << ", empirical fully hidden = " << std::boolalpha << measured.fully_hidden << '\n';
}
```

## Build and verify

Use CMake 3.20 or newer. In this workspace, run the following commands. The `oss-build-slot` prefix handles local build scheduling and can be omitted elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDRAFT_OVERLAP_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration builds with MSVC 19.44, use `--config Release` for the build and `-C Release` for CTest. The combined sanitizer option uses GCC or Clang. To build the library alone, configure with `-DBUILD_TESTING=OFF -DDRAFT_OVERLAP_BENCHMARK=OFF`.

## Benchmark and tables

```sh
./build-rel/overlap_model_bench --csv tables/tradeoffs.csv --markdown tables/tradeoffs.md
./build-rel/overlap_model_bench --full --csv full.csv --markdown full.md
```

The benchmark prints the frontier and peak grid speedup for each configuration. The checked-in [Markdown](tables/tradeoffs.md) and [CSV](tables/tradeoffs.csv) tables cover `K = 2..8` at 11 hit rates from 0 to 1 with default costs. The `--full` flag expands exports to the benchmark grid of 101 rates, 5 thread counts (1, 2, 4, 8, 16), 2 launch delays (0, 8 µs) and 2 sync delays (0, 4 µs). Each row includes the probability of positive CPU delay, `p_exposed`.

Each of the 707 distinct routing traces contains 100,000 layers. A seeded 64-bit generator supplies one uniform draw per expert using its upper 53 bits. Seeds start at 20261229 and increment in K-major order. The benchmark reuses the same draws across costs and fails if any of the 14,140 relative makespan errors reaches 1%.

### Measured Release run

On the Linux build host with GCC 13.3 and one simulator thread, the benchmark recorded the following rates. These timings measure simulator performance and exclude table formatting and file I/O.

| Operation | Count | Mean time | Throughput |
| --- | ---: | ---: | ---: |
| Analytical row, 64 sweeps | 904,960 | 63.06 ns | 15.86 million rows/s |
| Simulated routing layer | 70,700,000 | 10.44 ns | 95.76 million layers/s |

The worst relative makespan error was **0.691395%**, at three experts, an 81% hit rate, one modeled CPU thread and zero WDDM delays. The analytical mean was 19.919366 µs and the simulated mean was 19.781645 µs. All nine tests passed in GCC Release and Clang 18 Debug with ASan and UBSan.
