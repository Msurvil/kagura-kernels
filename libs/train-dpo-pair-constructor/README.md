# train-dpo-pair-constructor

Build Direct Preference Optimization datasets from scored completions in C++20.
The library uses only the standard library and is released under the [MIT license](LICENSE).

## Use

Add the project with `add_subdirectory` and link `dpo::pairs`. Set
`BUILD_TESTING=OFF` and `DPO_BUILD_BENCHMARK=OFF` for a library-only build.

```cpp
#include <dpo/jsonl.hpp>
#include <fstream>

int main() {
    using namespace dpo;
    const Candidate rows[]{
        {"p1", "a", "Four", 0.95, 1, Verification::Passed, "2 + 2?", "math"},
        {"p1", "b", "Five", 0.40, 1, Verification::Failed, "2 + 2?", "math"},
        {"p2", "a", "Six",  0.85, 1, Verification::Passed, "3 + 3?", "math"},
        {"p2", "b", "Nine", 0.20, 1, Verification::Failed, "3 + 3?", "math"},
    };
    Builder builder;
    builder.reserve(4, 2);
    auto data = builder.build(rows, {.strategy = Strategy::BestVsHardNegative,
                                     .min_margin = 0.25, .max_len_bias = 0.2,
                                     .validation_fraction = 0.5, .seed = 42});
    std::ofstream train("train.jsonl", std::ios::binary);
    std::ofstream val("val.jsonl", std::ios::binary);
    write_jsonl(data.pairs, train, val);
}
```

Keep the input records and their UTF-8 strings alive and unchanged while using
the result. The builder owns the pair buffer. Its next build, reserve or destruction
invalidates the view. Diagnostics are returned by value. Calling `reserve` with
the maximum input and output counts makes valid builds allocation-free.

## Selection

Supply a canonical, nonempty `prompt_hash` and a nonempty candidate ID.
Both compare byte for byte. A hash must have consistent prompt text and stratum.
Within it, identical records collapse and conflicting records for one ID throw.
Identical completion text keeps the highest score, breaking ties by ascending ID.
Use one length unit throughout, typically tokens.

Every pair has distinct IDs and a strictly positive score gap at least
`min_margin` (default 0). The relative length difference
`abs(a - b) / max(a, b)` must be at most `max_len_bias` (default 0.2).
Two zero lengths have bias 0. A single zero gives bias 1. Explicit verification
failures can only be rejected. Unspecified verification defaults to `Unknown`.

| Strategy | Result per prompt |
| --- | --- |
| `BestVsWorst` (default) | Highest eligible positive against the lowest-scoring compatible negative |
| `BestVsHardNegative` | Same positive against the highest-scoring compatible failure, falling back to the highest-scoring compatible negative |
| `AllValidMargins` | All qualifying pairs, sampled uniformly without replacement when capped |

The first two strategies fix the highest-scoring nonfailed candidate before
filtering negatives. They emit at most one pair, with weight 1. All score ties
use ascending ID. The cap `max_pairs_per_prompt` defaults to 8. Zero disables output.

For `AllValidMargins`, let N be the eligible pair count and K the retained count
for a prompt. A pair of margin m gets weight `(N / K) * m / sum_of_all_N_margins`.
Summing weighted losses estimates the prompt's margin-weighted mean loss.
Uncapped weights sum to one. Capped weights sum to one in expectation.
The reservoir stores only retained pairs. For n input rows and group sizes g,
sorting costs O(n log n) comparisons and all-pairs enumeration costs O(sum of g²).

Invalid UTF-8, nonfinite scores, inconsistent metadata or invalid settings throw
`std::invalid_argument`. Margins exceeding the finite double range throw
`std::overflow_error`. The minimum margin must be finite and nonnegative.
Both fractions must lie in [0, 1].

## Splits and diagnostics

Build the complete dataset in one call. Validation gets the nearest whole number
of covered prompts to `validation_fraction * covered_prompts` (default 0.1,
half rounds up). A prompt stays entirely in one split. Strata use the supplied
label or, if empty, the histogram bin of the strategy's largest margin before
sampling. Floor quotas plus the largest fractional remainders preserve the
global target. Seeded ranks order prompts within strata and break remainder ties.

The same input and seed (default 42) yield identical bytes across input permutations.
`write_jsonl` uses separate binary streams, prompt hash order, fixed key order,
UTF-8, locale-independent numbers and one LF per pair. Each line contains
`prompt_hash`, `prompt`, `stratum`, `chosen` and `rejected` text, both sides'
`_id`, `_length`, `_score` and `_verification` fields, `margin` and `weight`.

`diagnostics` counts input and unique candidates, input and covered prompts,
validation prompts and pairs per split. Coverage divides covered by input prompts.
Unweighted emitted-pair statistics include mean length bias, Pearson correlation
of the two lengths and a margin histogram with inclusive lower edges at
0, 0.1, 0.25, 0.5, 1, 2 and 5. Empty summaries and undefined correlations return zero.

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC 19.44. The commands below use the
repository's build-slot wrapper. Omit the wrapper on hosts without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDPO_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/dpo_pair_bench
```

The sanitizer option enables ASan and UBSan on GCC or Clang. With a multi-config
generator, select Release with `--config Release` when building and `-C Release`
when testing.

## Benchmark

The benchmark shuffles 60,000 synthetic records with a length bonus in the
reward, using 7,500 prompts, eight candidates each and seed 2026. It times
21 pre-reserved `AllValidMargins` builds after one warmup per setting, including
validation, sorting, splitting and diagnostics. Data generation and JSONL I/O
are excluded. Minimum margin is 0.15 and the cap is six pairs per prompt.

Measured on Linux x86-64 in Release with GCC 13.3. Throughput uses median latency.

| Max bias | Covered prompts | Pairs | Median | p95 | Pairs/sec | Mean bias |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00 | 7,499 | 44,953 | 18.69 ms | 19.31 ms | 2,405,060 | 0.461370 |
| 0.20 | 7,258 | 26,899 | 17.81 ms | 17.98 ms | 1,509,974 | 0.100150 |

The 0.20 limit reduced mean length bias by **78.29%** and retained **96.77%**
of input prompts. Timing varies by host.
