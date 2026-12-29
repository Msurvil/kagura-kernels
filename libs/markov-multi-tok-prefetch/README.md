# markov-multi-tok-prefetch

A standalone [MIT](LICENSE) C++20 library for predicting MoE expert demand one
and two layers ahead across 1–8 speculative tokens. Only the standard library is
required. The scheduler emits requests and cancellations. The caller handles I/O.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_markov_prefetch

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DMARKOV_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

Use CMake 3.20+ and GCC, Clang or MSVC. For multi-config generators append
`--config Release` to the build and `-C Release` to CTest. Combined ASan/UBSan
requires GCC or Clang. To embed, use `add_subdirectory` and link
`markov_prefetch::markov_prefetch`. Set `BUILD_TESTING` and
`MARKOV_BUILD_BENCHMARK` to `OFF` for a library-only build.

## Online use

```cpp
#include <markov_prefetch/markov_prefetch.hpp>
#include <array>

int main() {
    using namespace markov_prefetch;
    Predictor model({12, 256, 16, 0.95}); // layers, experts, R, decay
    Scheduler scheduler(model, {});
    const std::array<Expert, 2> from{3, 7}, to{9, 12};
    model.observe(0, 2, from, to); // One token from a previous batch.
    scheduler.set_residency(2, 9, Residency::ram);

    const std::array<Expert, 4> active{3, 7, 3, 5}; // Two tokens, top_k = 2
    scheduler.begin_layer(0, active);
    const auto issued = scheduler.schedule(model);
    const bool predicted = issued.size() == 1 && issued[0].candidate.expert == 12;
    scheduler.finish_batch(); // Early exit cancels the outstanding request.
    return predicted ? 0 : 1;
}
```

- Call `begin_layer` in increasing order, process its skipped-layer cancellations,
  then use `schedule` to issue new requests. Call `finish_batch` even on early exit.
  Request spans last until the next layer or batch boundary. Residency and metrics
  persist. Each instance owns its scratch space and needs serialized access.
- Once layer L is observed, train `observe(L-d, d, from, to)` per token for
  each valid distance. Both tables learn directly from paired routes. Each
  source observation decays its row by `decay` in (0, 1] and adds one to its
  weight and each active target count. The probability is count divided by
  source weight. A truncated row keeps R winners and one challenger. Eviction
  loses history, so these counts are approximate. Use decay below 1 for shifts.
- `rank` deduplicates source IDs across tokens and evaluates
  `-expm1(sum(log1p(-P(e|u))))` over distinct sources, assuming independent
  activations. A certain event gives 1. Cold rows contribute nothing. Ranking,
  learning and scheduling use preallocated storage with no hot-path allocations.
- Both distances compete by descending probability, then nearer layer, then
  smaller ID. The threshold is inclusive. RAM, VRAM and pending (layer, expert)
  pairs are excluded. The smaller of the count cap and whole experts fitting
  the byte cap applies to both the issuing layer and each target layer.

## Traces and metrics

[trace.hpp](include/markov_prefetch/trace.hpp) provides generation, reading,
writing, online replay and Pareto evaluation. Run `bench_markov_prefetch --csv FILE`
or `--binary FILE` to replace the sweep input. Timings always use synthetic data.

- CSV begins with five decimal values `batches,layers,experts,tokens,top_k`.
  Each subsequent row holds exactly `tokens * top_k` comma-separated IDs for
  one layer, in batch then layer order, grouped by token. Use zero-based IDs,
  distinct within a token, with no spaces or labels.
- Binary starts with ASCII `MTP1`, the same five fields as little-endian uint32,
  then the same IDs as little-endian uint16. Open binary streams in binary mode.
- The generator uses seeded MT19937 and integer Zipf(1) sampling. By default
  65% of draws select a one-step transition and 15% a direct two-step transition.
  Missing history falls back to Zipf. Replay never trains on future demand.

A hit is a pending request matching distinct nonresident demand at its target.
Hit rate divides hits by all such demands, including layer 0. Each hit saves
`min(miss_stall_ms, distance * layer_time_ms)`. Unused and cancelled requests
each incur full wasted bytes. After `finish_batch`, issued equals hits plus
unused plus cancelled. Net stall reduction divides gross saved time minus the
waste penalty by baseline demand stall time. Both ratios return zero for empty
denominators. Stall times are model estimates, independent of measured CPU time.

## Measured example

GCC 13.3, Linux, Release `-O3`, 12 layers, E=256, top_k=8, R=16, decay=0.95.
Prediction and scheduling include demand resolution and batch boundaries.
The median of seven 6,144-layer runs excludes training and trace generation.
The model trained on 96 batches with seed 42. Timing used seed 123, budget 8
and threshold 0.10. Latencies vary by machine.

| M | ns/layer | µs/layer |
|--:|---------:|---------:|
| 1 | 5,410.7 | 5.411 |
| 4 | 11,645.0 | 11.645 |
| 8 | 13,290.4 | 13.290 |

Selected points from the 16-policy cold replay, M=4, 256 batches, seed 42.
Each transfer is 1 decimal MB. A miss costs 1 ms, each layer hides up to
0.5 ms and each wasted request costs 0.1 ms. Pareto points maximize hit rate
and minimize wasted bytes across the full sweep.

| Budget | Threshold | Hit rate % | Wasted MB | Net stall reduction % | Pareto |
|-------:|----------:|-----------:|----------:|----------------------:|:------:|
| 2 | 0.99 | 3.35 | 1,936 | 2.09 | yes |
| 4 | 0.10 | 6.43 | 4,821 | 4.11 | yes |
| 8 | 0.97 | 8.09 | 7,270 | 4.89 | yes |
| 8 | 0.90 | 10.45 | 9,073 | 6.43 | yes |
| 8 | 0.10 | 12.07 | 10,552 | 7.51 | yes |
| 16 | 0.97 | 10.64 | 12,222 | 6.14 | no |
| 16 | 0.90 | 14.44 | 15,142 | 8.56 | yes |
| 16 | 0.10 | 23.04 | 22,333 | 13.79 | yes |
