# eval-expert-entropy-probe

Measure how a mixture-of-experts router distributes work across layers and how
that distribution changes between traces. The C++20 library uses only the
standard library and is released under the [MIT license](LICENSE).

## Quick start

Add this directory with CMake's `add_subdirectory` and link
`entropy_probe::entropy_probe`. The following program compares two prefill
histograms and reports aggregate health after one decode event.

```cpp
#include <entropy_probe/dashboard.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace entropy_probe;
    using Bins = std::array<Count, 4>;
    Probe before(1, 4, true), after(1, 4, true);
    if (!before.add_histogram(0, Bins{25, 25, 25, 25}, Phase::prefill) ||
        !after.add_histogram(0, Bins{94, 4, 2, 0}, Phase::prefill) ||
        !after.record(0, 0, Phase::decode)) {
        return 1;
    }

    Analyzer analyzer(after.experts(), {.dead_epsilon = 0.01, .collapse_threshold = 0.9});
    if (auto stats = analyzer.analyze(after, 0)) {
        std::cout << "Effective experts = " << stats->effective_experts << '\n';
        for (auto id : analyzer.dead_experts()) {
            std::cout << "Dead expert " << id << '\n';
        }
    }
    if (auto shift = entropy_probe::compare(before, after, 0, Phase::prefill)) {
        std::cout << "TV = " << shift->total_variation << '\n';
    }
    std::cout << markdown_dashboard(after);
}
```

## Streaming contract

- Layers and experts use zero-based indices. Call `record(layer, expert, phase, weight)`
  for each assignment, including each selected expert in top-k routing. Weight
  defaults to one. `add_histogram(layer, bins, phase)` adds exactly E unsigned
  64-bit counts. A zero weight is a valid no-op.
- The default probe aggregates all events. With phase splitting enabled, every
  write requires `Phase::prefill` or `Phase::decode` and also updates the aggregate.
  Reads default to `Phase::all`. `counts()` returns a live view in expert ID order.
  `clear()` resets all layers and phases.
- A rejected write returns `false` without changing any counters. This covers
  invalid indices, widths, phases and overflow of a layer's 64-bit total.
  Invalid reads throw `std::out_of_range` for a bad layer or `std::invalid_argument`
  for an unavailable phase. Dimensions must be positive.
- Construction allocates L × (E + 1) counters, tripled for phase splitting.
  Each analyzer reserves O(E) scratch space. Recording takes O(1), histogram
  ingestion and comparison O(E), and analysis O(E log E) per layer. These
  operations allocate no heap memory on valid inputs. Formatting Markdown allocates.
  Pause writes while reading and use one analyzer per concurrent reader.

## Reading a layer

For counts `c_i`, total `N` and probabilities `p_i = c_i / N`, all logarithms
are natural. Empty layers return `std::nullopt` and appear as **no data**.

| Field | Definition |
| --- | --- |
| `entropy`, `normalized_entropy` | H = −Σ pᵢ log pᵢ over positive bins, and H / log E. For E = 1 the normalized value is 1. |
| `effective_experts`, `normalized_perplexity` | exp(H) and exp(H) / E. |
| `gini` | Sum of absolute count differences over unordered pairs divided by E × N. Ranges from 0 to (E − 1) / E. |
| `cv` | Population standard deviation of counts divided by their mean, including unused experts. |
| `top1_share`, `top10pct_share` | Largest share and combined share of the largest ceil(E / 10) bins. |
| `zipf` | OLS with intercept on log(count) against log(rank), descending positive counts starting at rank 1. Alpha is the negative slope. Fewer than two ranks give no fit. Flat counts give alpha 0 and undefined R². |
| `dead_count`, `collapsed` | Strict tests pᵢ < `dead_epsilon` (default 1e-6) and top share > `collapse_threshold` (default 0.9). Both thresholds must be in [0, 1]. |

`dead_experts()` lists IDs in ascending order until the next analysis.
`compare(before, after, layer, phase)` matches expert IDs in equal-shaped probes.
It returns KL(before ‖ after) = Σ pᵢ log(pᵢ / qᵢ) in nats and total variation
½ Σ abs(pᵢ − qᵢ). KL is infinite if a previously used expert disappears.
Either trace being empty at the requested layer and phase gives `std::nullopt`.

## Build and verify

Use a C++20 compiler and CMake 3.20+ for the commands below. The repository uses `oss-build-slot`
to schedule builds and tests. Outside that environment, omit the wrapper prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/entropy_probe_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENTROPY_PROBE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option combines ASan and UBSan on GCC or Clang. For a
multi-configuration MSVC build, add `--config Release` to the build and
`-C Release` to CTest. The benchmark is then in `build-rel/Release/`.

## Benchmark

The single-threaded benchmark replays a fixed trace (seed 2026) of 100,000
tokens through 40 layers with 64 experts. It records prefill for the first
quarter and decode for the rest. Layers 0–9 sample uniform routing, 10–19
follow a Zipf law, 20–29 restrict the available experts and 30–39 increasingly
favor one expert. Each pass analyzes all 40 aggregate histograms.

One routed token means one assignment at one layer, giving 4,000,000 per pass.
The benchmark prints a Markdown dashboard after timing. Trace generation,
reset and formatting are excluded.

Measured on Linux x86-64 with GCC 13.3 in Release mode, using the median
of nine passes after one warm-up. Timing varies by machine and system load.

| Measurement | Result |
| --- | ---: |
| Recording and analysis throughput | 410.094 Mtokens/s |
| Elapsed time per pass | 9.754 ms |
| Time per route | 2.438 ns |
| Analysis of 40 accumulated histograms | 97.790 µs |

The run produced checksum 230.362. Layer 10 recovered alpha 1.0015 with
R² 0.9996. Layer 29 had 20 dead experts. Layer 39 triggered a collapse
alert with a 90.12% top share despite using all 64 experts.
