# draft-markov-logit-booster

A standalone C++20 library that adjusts speculative draft logits using recently
accepted tokens. It has no external dependencies. The MIT license is in [LICENSE](LICENSE).

## Build and verify

Use CMake 3.20 or newer. The commands below use this workspace's build wrapper.
Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/markov_booster_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDRAFT_MARKOV_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Link the `draft_markov` target. On Windows with MSVC 19.44, use `--config Release`
for multi-configuration builds and `-C Release` for CTest. Combined ASan and UBSan
are for Linux GCC or Clang. AVX2 uses a separate translation unit with runtime
dispatch on x86. Set `DRAFT_MARKOV_AVX2=OFF` to build only the scalar path.

## Predict, then learn

```cpp
#include <draft_markov/booster.hpp>
#include <array>

int main() {
    namespace dm = draft_markov;
    dm::TransitionCounter counter({.vocabulary_size = 8});
    dm::LogitBooster booster;
    for (dm::Token t : {1, 2, 3, 1, 2}) {
        if (!counter.accept(t)) return 1;
    }

    std::array<float, 8> logits{}; // Replace with the draft head's scores.
    std::array<float, 8> probabilities{};
    dm::Features features{};
    const auto bias = counter.lookup();
    if (!booster.boost(logits, probabilities, bias, &features)) return 1;

    // After verification, use the realized token and the original prediction.
    const dm::Token target = 3;
    if (!booster.learn(bias, probabilities, target)) return 1;
    return counter.accept(target) ? 0 : 1;
}
```

- Feed only accepted tokens. `reset_context()` clears history at a sequence boundary
  and keeps counts. Give each stream its own state or synchronize mutations,
  including lookups that refresh recency.
- Pass unique token IDs as the last argument to `boost`, `add_bias` and `learn` to
  operate on a shortlist. The softmax then covers just those candidates.
  If the verified token was absent, `learn` returns false and leaves beta unchanged.
  Still feed the accepted token to the counter.
- Inputs and outputs may coincide or be disjoint. Negative infinity masks a token.
  Invalid lengths, out-of-range IDs, NaN, positive infinity and all-masked logits
  fail before writing output. `learn` expects probabilities from the same prediction.
- Omit the features pointer to skip two entropy scans. `bigram_hit` and `trigram_hit`
  indicate positive retained context mass. `entropy_drop` is the decrease in nats.
  `top1_margin_gain` is the increase in the top-two probability gap.

## Model and bounds

Separate open-addressed tables evict the least recently used context at each cap.
Zero capacity disables that order. Counts decay lazily by `2^(-age / half_life)`
in accepted-token time. Zero half-life disables decay. Each row holds at most
`rank` successors (1–16). On overflow, the incoming count and all retained counts
decrease by the lesser of one and the minimum count. Zero counts drop out. This
approximates heavy successors when a context has more than `rank` distinct outcomes.

Let `c2` and `c3` be retained counts, `N2` and `N3` their row sums, `a` the uniform
prior mass and `m` the backoff mass. Both masses must be positive.

```text
P2(v) = (c2(v) + a/V) / (N2 + a)
P(v)  = (c3(v) + m P2(v)) / (N3 + m)
log P(v) = log_floor + delta(v)
```

A lookup owns up to `2 * rank` corrections, sorted largest first. Keep the snapshot
alive while using its `entries()` span. `add_bias` adds `beta * log P(v)` in place.
`boost` omits the common floor, centers logits and normalizes with a double-precision
sum. With no hits the probabilities equal the original softmax. For boosted
probabilities `q` and target `y`, the log-loss gradient is
`sum(q(v) * delta(v)) - delta(y)`. The update subtracts the learning rate times
this gradient and clamps beta to `[0, max_beta]`.

The counter preallocates storage proportional to the sum of the context caps times
the rank, independent of vocabulary size. `stats().storage_bytes` excludes allocator
overhead and caller buffers. Updates, lookup, fusion, normalization, features and
learning require no heap allocations after construction. Full scoring costs
`O(V + R)`, candidate scoring `O(K R)` and full-vocabulary learning `O(R)`.

## Measured benchmark

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, AVX2, one thread. The counter
reserved 107,808 bytes for 128 bigram and 512 trigram rows at rank 8.
Each row below reports the run with median full latency among three runs.
Times are means over 1,768 predictions. Full includes lookup and normalized
boost. K128 measures only the 128-candidate boost. Timings exclude optional
features, draft generation, evaluation, learning and token updates.

| Vocabulary | Lookup ns | Full ns/step | K128 ns | Full steps/s | Million logits/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 199.1 | 28,739.6 | 263.8 | 34,795 | 1,140.2 |
| 65,536 | 192.4 | 46,460.4 | 262.1 | 21,524 | 1,410.6 |
| 131,072 | 221.2 | 96,987.7 | 277.7 | 10,311 | 1,351.4 |

| Vocabulary | Draft top-1 | Boosted top-1 | Gain (points) | Expected acceptance, draft → boosted |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 32.58% | 71.10% | +38.52 | 16.09% → 69.58% |
| 65,536 | 32.58% | 71.04% | +38.46 | 16.08% → 69.52% |
| 131,072 | 32.58% | 70.98% | +38.40 | 16.06% → 69.46% |

The frozen byte-bigram draft trains on separate examples. Each code and structured
record sample in [bench/trace.hpp](bench/trace.hpp) repeats eight times, starting
with a fresh counter per sample. Scoring precedes every update. Expected acceptance
is the mean probability assigned to the realized token under a one-hot verifier.
These synthetic traces measure repetition benefits. Live verifier behavior and
end-to-end decoding speed depend on the target model and workload.
