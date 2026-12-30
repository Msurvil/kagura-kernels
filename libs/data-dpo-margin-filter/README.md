# data-dpo-margin-filter

A standalone C++20 library for filtering DPO preference pairs and scheduling
training batches. It uses the standard library and ships under the [MIT license](LICENSE).

## Use

Add this directory with `add_subdirectory` and link your target to `dpo::filter`.
Each `dpo::PreferencePair` holds a 64-bit prompt ID, two 32-bit token counts,
two scores, and four sequence log probabilities in the order shown below.

```cpp
#include <dpo/dpo.hpp>
#include <iostream>
#include <vector>

int main() {
    // ID, lengths (c, r), scores (c, r), policy logp (c, r), reference logp (c, r)
    const std::vector<dpo::PreferencePair> input{
        {7, 40, 30, 4, 3, -12, -14, -16, -14},
        {7, 30, 40, 4, 3, -11, -16, -14, -15},
        {7, 35, 35, 4, 2, -11, -13, -15, -12},
        {7, 35, 35, 4, 3, -12, -12, -12, -12}
    };
    const dpo::RewardConfig rewards{0.1, 0.001};
    dpo::PromptSplitter split({12345, 1500, 2500});
    std::vector<dpo::PreferencePair> train(input.size());
    train.resize(split.select(dpo::Split::Train, input, train));
    const dpo::MarginFilter margin({0.1, 1.0}, rewards);
    train.resize(margin.apply(train, train).kept);
    dpo::LengthDebiasFilter balance(train.size(), {42});
    train.resize(balance.apply(train, train));

    dpo::CurriculumScheduler schedule(train.size(),
        {dpo::Curriculum::EasyToHard, 2, 32, 42, rewards});
    schedule.prepare(train);
    std::vector<std::size_t> buffer(schedule.epoch_size(0));
    for (std::size_t e = 0; e < 2; ++e) {
        const auto batches = schedule.epoch(e, buffer);
        for (std::size_t b = 0; b < batches.batch_count(); ++b) {
            for (auto i : batches.batch(b)) {
                std::cout << e << ' ' << train[i].prompt_id << ' '
                          << dpo::reward(train[i], rewards).adjusted << '\n';
            }
        }
    }
}
```

## Filtering and measurement

1. **Split first.** A fixed hash of the seed and prompt ID assigns every row
   for a prompt to the same split even across shards. Validation and test weights
   are in basis points, with the remainder going to training. Defaults are
   10% each for validation and test. Use stable IDs and the same config throughout.
2. **Filter by margin.** With `d = chosen_len - rejected_len`, the library computes
   `delta_r = beta * ((logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected))`
   and `adjusted = delta_r - length_penalty * d`. The default penalty is zero.
   Adjusted margins below `-tau_flip` count as suspected flips. Of the rest,
   those below `tau_min` count as low margin. A margin equal to `tau_min` passes.
3. **Match lengths.** The filter groups by score outcome and by the ratio of
   longer to shorter length in intervals of width 0.25 starting at 1. A single
   zero length gets its own ratio group. Equal lengths always pass. In each
   group the filter pairs opposite signs of `d` with equal absolute gaps and
   uses a seeded priority to subsample ties. It preserves original row order.
   Exact matching cancels the signed gap within each outcome, so the mean gap
   and score-win covariance are zero up to rounding. One-sided groups can
   disappear entirely. Set `max_gap_mismatch` in tokens to allow inexact
   matches and check the resulting bias and retention.
4. **Measure.** `bias_stats` returns the row count, mean gap and two optional
   Pearson correlations. `win_correlation` uses the chosen score against the
   rejected score (win 1, tie 0.5, loss 0). When chosen always wins, use
   `preference_correlation` to measure the length association of the label.
   It includes both orientations `(1, d)` and `(0, -d)`, giving
   `mean(d) / rms(d)`. A zero-variance variable yields `std::nullopt`.

## Curricula

Each prepared schedule partitions the rows into disjoint, nearly equal epoch
slices. Each row appears once across the full schedule. Earlier slices get
any extra rows. A seeded shuffle within each batch keeps incomplete batches.

| Mode | Order before batch shuffling |
| --- | --- |
| `EasyToHard` | Highest adjusted margin first |
| `HardMining` | Lowest adjusted margin first |
| `BandedInterleaved` | Shuffle each difficulty third and take turns drawing from each |

Call `refresh(e, rows)` after updating model values in place to rerank the
remaining rows from epoch `e` onward. Keep row count and positions fixed.
The seed, input order, scores, log probabilities and configuration determine
the schedule. Epochs can be read in any order. Batch views refer to the
caller’s index buffer and are overwritten when that buffer is reused.

Selection accepts in-place compaction or a separate buffer as large as the
input. Construct the length filter and scheduler with the maximum row count.
Successful processing uses preallocated storage. Matching and ranking cost
O(n log n) time and O(n) workspace. Epoch generation costs O(slice size).
Use finite values, positive beta and nonnegative thresholds. Invalid values,
overflow, insufficient capacity and invalid indices raise standard exceptions.

## Build and verify

Use CMake 3.21 or newer. The optional `oss-build-slot` prefix limits local build
concurrency and can be omitted where the wrapper is unavailable.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/dpo_filter_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDPO_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration generators, select Release with `--config Release`
when building and `-C Release` when testing. The combined sanitizer option
requires both AddressSanitizer and UndefinedBehaviorSanitizer.

## Measured benchmark

The Release run on Linux with GCC 13.3 used seed 20261229 and one million
synthetic rows with repeated prompts. Longer chosen responses were more likely
to score a win. The benchmark runs the training split through both filters and
an eight-epoch banded schedule with batches of 64.

| Stage | Pairs | Mean gap (tokens) | Win correlation | Preference correlation |
| --- | ---: | ---: | ---: | ---: |
| Training split | 799,654 | 20.1465 | 0.550899 | 0.508764 |
| Margin filter | 664,302 | 20.1659 | 0.551172 | 0.509260 |
| Exact length matching | 176,680 | 1.13e-15 | 3.72e-18 | 2.86e-17 |

The margin filter removed 95,517 low margins and 39,835 suspected flips.
Exact matching retained 22.1% of the training split. The benchmark checks
index coverage, split membership and identical output across runs.

Median total time was **88.193 ms** or **9,067,050 input pairs/sec** over five
timed runs after one warm-up. Stage medians were 71.962 ms for filtering and
16.193 ms for scheduling (10,910,935 retained pairs/sec). Median epoch
generation took 0.103 ms. Timings exclude data generation, splitting, workspace
construction, bias measurement and verification. Throughput varies by host.
