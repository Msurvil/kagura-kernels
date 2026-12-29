# prefill-warm-expert-seeder

This dependency-free C++20 library turns prefill routing events into a per-layer
list of experts to load into VRAM before decode step 0. It runs on the CPU.
The caller owns the cache, loads the selected experts and keeps static cores pinned.

## Build and test

Use CMake 3.21 or newer and a C++20 compiler. The top-level build includes nine
CTests and a deterministic benchmark. The commands below use the repository's
build-slot wrapper. On a standalone machine omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/warm_seeder_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DWARM_SEEDER_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option uses GCC or Clang. For a multi-configuration MSVC build,
pass `--config Release` to the build and `-C Release` to CTest. To embed the
library, use `add_subdirectory` and link `warm_seeder::warm_seeder`.

## Example

```cpp
#include <warm_seeder/replay.hpp>
#include <array>
#include <iostream>

int main() {
    namespace ws = warm_seeder;
    ws::Histogram h(1, 4, 2, ws::Weighting::exponential(1));
    const std::array<ws::ExpertId, 2> early{1, 2}, late{3, 1};
    const std::array gates{0.75f, 0.25f};
    if (!h.add(0, {0, early, gates}) || !h.add(0, {1, late, gates})) {
        return 1;
    }

    ws::WarmSeeder seeder(4, {{1, 2, {0}}}); // min 1, max 2, pin expert 0
    const auto seeds = seeder.global(h, 1);  // load expert 3 in layer 0
    const std::array<ws::ExpertId, 4> decode{3, 3, 3, 3};
    const auto result = ws::replay(seeder, h, seeds, {1, decode});
    std::cout << seeds[0][0] << ' ' << result.weighted.hit_rate() << '\n';
}
```

## Scoring and budgets

Construct a histogram with positive layer and expert counts and the full prompt
length (possibly zero). For each zero-based token position `t`, call `add` once
per routed layer. Events can arrive out of order. Repeated calls contribute
again. Every dispatch increments a 64-bit frequency and adds `weight(t) * gate`
to double-precision utility. Gates are finite nonnegative floats and need no
normalization. Invalid indices, empty or mismatched spans, duplicate IDs, invalid
gates and counter overflow return `false` without changing either histogram.

Weights are precomputed. With prompt length `T` and age `a = T - 1 - t` the
policies use the following formulas.

| Factory | Token weight |
| --- | --- |
| `uniform()` | 1 |
| `exponential(h)` | `2^(-a/h)` for positive half-life `h` in tokens |
| `linear_tail(n, peak)` | `1 + (peak - 1) * max(0, 1 - a/min(n,T))` for positive width and peak ≥ 1 |
| `dual_window(p, u, n, v)` | Add `u` if `t < p` and `v` if `a < n`. Overlaps add both. Other tokens get zero. |

Each histogram needs one writer. Storage is `O(layers * experts + T)`.
`add` takes `O(top_k)` time. Neither `add` nor `clear` allocates. Construction,
selection and replay may allocate. `clear` preserves dimensions and weights.

* `seeder.fixed(h, counts)` takes one exact dynamic slot count per layer.
* `seeder.global(h, budget)` reserves minima, then repeatedly picks the highest
  remaining marginal gain across layers. Each layer offers its best remaining
  unpinned expert. Gains decrease or stay flat within a row, so this maximizes
  total utility for equal-cost slots under the caps.

Pinned IDs never consume dynamic slots. Maxima are clipped to the unpinned
population. The global plan fills all feasible slots up to the budget, including
zero-score ties. Higher scores come first, then lower layer and expert IDs.
Infeasible minima, invalid fixed counts and malformed configurations throw
`std::invalid_argument`. Pass `Ranking::frequency` to rank by dispatch count
without weighting by gates or token position.

## Replay

Supply complete steps of distinct IDs per route in `[step][layer][rank]` order.
Replay processes up to 32 steps in rank order. All policies use the supplied
plan's per-layer capacities and always hit on pinned experts. Dynamic LRU starts
empty, seeded by frequency, or seeded by the supplied plan. The first seed in a
row starts most recently used. Every miss loads the requested expert if space
is available or evicts the least recently used expert if the cache is full.
A zero-capacity layer serves only its pins from cache.

`misses` includes repeat misses after eviction. `cold_misses` counts misses on
the first decode access to each layer–expert pair. `steps_to_steady` counts the
steps before the first run of four steps each reaching 90% hits, or is empty
if no run qualifies. Pass a `SteadyState` to change the rate and run length.
An empty trace has zero requests and a reported hit rate of zero.

## Benchmark

The fixed-seed workload uses 40 layers, 2,048 prefill tokens, 128 experts per
layer and top-4 routing. Half of each layer's active set changes for the final
192 tokens and persists through decode. Routes also sample pinned and background
experts. The global budget is 480 dynamic slots with 8–16 per layer, four
additional pins per layer and a 48-token half-life.

On Linux x86-64 (Ryzen 7 5800X, GCC 13.3 Release), 51 runs after five warmups
gave median times of **1,648.96 µs** for clearing and accumulating the histogram
(49.68 million layer routes/s), **23.26 µs** for global seed selection and
**1,672.97 µs** combined. Timings exclude setup, trace generation, replay and
device transfers.

| Initial cache | Hit rate over 32 steps | Misses / 5,120 requests | First-touch misses | Steps to steady |
| --- | ---: | ---: | ---: | ---: |
| Cold LRU | 86.86% | 673 | 551 | 7 |
| Prefill frequency | 91.02% | 460 | 338 | 7 |
| Exponential utility | 95.39% | 236 | 114 | 0 |

On this synthetic trace, exponential seeding avoided 437 first-touch misses
versus cold LRU and 224 versus frequency. The benchmark reported hit-rate gains
of 8.54 and 4.37 percentage points, respectively. Gains depend on how well
prefill predicts the next routes.

## License

MIT. See [LICENSE](LICENSE).
