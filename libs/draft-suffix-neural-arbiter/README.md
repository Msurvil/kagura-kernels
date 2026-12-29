# draft-suffix-neural-arbiter

A standalone C++20 library for choosing speculative tokens from recent context and a caller-supplied neural draft model. The target verifier retains control of every committed token. The library has no external dependencies. See [LICENSE](LICENSE) for the MIT terms.

## Build and verify

Use CMake 3.20 or newer and a C++20 compiler. Link the static target `dsna`. The commands below use the workspace build scheduler. Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/arbiter_bench --check

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDSNA_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The sanitizer option enables ASan and UBSan on GCC and Clang. For multi-configuration builds on Windows, use `--config Release` for the build and `-C Release` for CTest. Set `BUILD_TESTING=OFF` and `DSNA_BUILD_BENCH=OFF` for just the library.

## Integrate a decoder

Keep an index and arbiter per stream. Seed the index with the prompt. Implement `DraftSource::generate(prefix, output)` to generate **after** the supplied prefix from the current committed context. Return the number written, possibly zero. Defer changes to persistent model state until verification.

```cpp
#include <dsna/arbiter.hpp>

template<class Verify>
dsna::Outcome step(dsna::SuffixIndex& index, dsna::ProposalArbiter& policy,
                   dsna::DraftSource& model, double confidence, Verify verify) {
    constexpr std::size_t k = 7;
    const auto matches = index.lookup(k);
    const auto proposal = policy.propose(matches.view(), k, confidence, model);
    // Return committed target tokens from this root, including any correction or bonus.
    const auto committed = verify(proposal.primary.view(), proposal.alternate());
    const auto outcome = policy.observe(proposal, committed);
    index.append(committed);
    return outcome;
}
```

* **Index.** A 32,768-token ring stores 32-bit token IDs. Rolling prefix hashes select buckets for lengths 2 through 16. Exact comparisons resolve collisions. Each key tracks the live count and newest occurrences with at least one observed continuation. Lookup returns up to four distinct distances, longest match first and newest first within a length. Overlaps are valid. Each owned continuation ends at the current context or the requested limit, capped at 32 tokens.
* **Selection.** Supply a cheap pre-draft confidence in [0, 1]. Each match length and confidence bin (eight bins) tracks separate conditional acceptance rates per source and token offset. Four prior observations smooth each estimate. Counts halve at 256 trials. The suffix prior uses length, frequency and distance. The neural prior uses the hint. Summing cumulative survival probabilities estimates accepted tokens. The policy keeps the strongest suffix and maximizes (1 + expected accepted tokens) divided by estimated step cost. Configure `Costs` in nanoseconds for your decoder.
* **Paths.** `SuffixOnly` can skip inference. `NeuralOnly` drafts at the root. `HybridStitch` either drafts the remaining budget after a suffix prefix with at least 80% estimated survival or exposes two disagreeing paths with `two_branches` set. The tree estimate discounts the weaker path by the stronger path's first-token success probability. Identical paths collapse. Verification chooses the longest accepted prefix, breaking ties in favor of the primary path.
* **Feedback.** Call `observe` once per verified step. Learning stops at the first failure or the end of available evidence. A rejected stitch prefix provides no neural training signal. `telemetry()` splits accepted tokens by source. The stitched count overlaps those totals. Counterfactual counts compare the retained suffix and any available root draft against the same verified tokens. Optional shadow drafts affect telemetry only. Unverified tails remain unknown. Net latency saved estimates full-root draft cost minus requested draft cost, extra branch cost and optional caller-supplied overhead at the same roots.
* **Storage.** Construction reserves about 4.13 MiB for the index and 34 KiB for the rate table. Index updates, lookup, arbitration and feedback use fixed storage. The caller controls allocations in its callbacks. Call `clear()` on the index and `reset()` on the arbiter to discard context and learning respectively.

## CPU replay measurements

Linux x86-64, 5800X, GCC 13.3 Release, one thread, K = 7. Each throughput value is the median of three wall-clock runs. A separate instrumented pass measures mean lookup and arbitration times with draft execution excluded.

| Synthetic trace | Lookup ns/step | Arbitration ns/step | Combined ns/step | Suffix tok/s | Neural tok/s | Hybrid tok/s | Gain vs suffix | Gain vs neural |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Balanced, 9,920 tokens, 51.0% code | 157.5 | 225.7 | 383.2 | 38,917 | 57,224 | 80,276 | +106.28% | +40.28% |
| Prose-heavy, 14,272 tokens, 35.4% code | 169.8 | 196.9 | 366.7 | 31,234 | 59,264 | 77,027 | +146.61% | +29.97% |

The fixed-seed traces alternate edits to a grid loop with generated sentences containing three-word dependencies. A 48-unit ReLU draft learns a classifier on separate training text and estimates confidence on validation text. The target replays synthetic hidden states through a dense 128-by-256 output projection. Both tree paths share the greedy target output. The benchmark checks target parity on every step.

Timing includes drafting, target projection, verification, feedback and index maintenance where applicable. Setup and training are excluded. Pure suffix takes the longest, most recent match. Pure neural always drafts and skips index maintenance. The arbiter uses fixed cost estimates of 60 µs per verification, 4 µs per draft token and 0.5 µs per extra branch. These estimates guide decisions only.

The hybrid skipped 759 of 1,555 calls on the balanced trace and 1,008 of 2,282 on the prose-heavy trace. It offered 101 and 64 trees respectively. Single-path stitching contributed only one accepted token across these traces. The eight tests also exercise conditioned stitching, counterfactual attribution, allocation counts, ring boundaries, hash collisions, brute-force parity and deterministic replay.

Use `--check` to require a higher median than both baselines on each trace. These measurements describe this CPU fixture. Production gains depend on the model, target batching, input mix and hardware.
