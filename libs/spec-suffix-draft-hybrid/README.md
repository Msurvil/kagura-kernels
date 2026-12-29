# spec-suffix-draft-hybrid

A standalone C++20 speculative drafter for `uint32_t` token streams. Exact repetitions can supply the entire draft with zero neural calls. A synchronous callback handles misses and can complete short drafts. The caller verifies every proposal. MIT licensed under [LICENSE](LICENSE), with no external library dependencies.

## One round

Link the CMake target `spec_suffix`. This example proposes `1 2 3 4` from history and `5 6` from a toy callback. The verifier accepts the first two tokens and emits a correction.

```cpp
#include <spec_suffix/hybrid_draft_router.hpp>
#include <array>

int main() {
    using namespace spec_suffix;
    SuffixAutomaton index(32768);
    for (Token t : std::array<Token, 8>{1, 2, 3, 4, 1, 2, 3, 4})
        index.extend(t);

    RouterConfig config;
    config.blend = true;
    HybridDraftRouter router(config, [](auto context, auto prefix, auto out) {
        Token last = context.empty() ? 0 : context.back();
        if (!prefix.empty()) last = prefix.back();
        for (auto& token : out) token = ++last;
        return out.size();
    });

    std::array<Token, 6> buffer{};
    const Draft draft = router.draft(index, buffer);
    for (Token t : draft.tokens.first(2)) index.extend(t);
    index.extend(99);
    router.finish(2, 3);
}
```

- `index.query(context, K)` finds the longest suffix with a known follower. Each position enters the SAM when its follower arrives. Frequency counts all eligible occurrences, including overlaps. The earliest occurrence supplies up to K tokens. A zero budget still returns match metadata. History and match spans expire on mutation.
- Capacity is 1 through 2²⁸ tokens. The next extension after a full buffer starts a fresh history. Manual `reset()` also reuses storage. To preserve a longer model context across resets, use `router.draft(index, full_context, buffer)`.
- The router queries the last `max_match_len` tokens (default 64). A hit requires length L ≥ `min_match_len` (4) and score `(L / (L + 1)) * (frequency / (frequency + 1))` ≥ `min_confidence` (0.4). This heuristic rewards longer and more frequent matches.
- The callback receives the full supplied context, the proposed suffix prefix and the remaining writable span. It returns the count written. Blending defaults to off. Keep the output separate from all inputs. Draft tokens borrow the output buffer. Use one router per decoding stream and finish each successful call exactly once.

## Cost and telemetry

Compressed transition tries test at most 32 bits. The SAM creates a linear number of transitions, including copies on state splits. A blocked Euler tour of the suffix-link tree counts end positions online. Rank updates and reads touch at most ten levels under the capacity bound (logarithmic in capacity if generalized). With these fixed limits, extension is amortized O(1), query is O(L) for L input tokens and copying adds O(K). Storage is O(capacity). Valid hot paths allocate nothing after construction, assuming an allocation-free callback.

`router.telemetry()` aggregates finished rounds. Suffix hit ratio includes blended rounds. Each source's `mean_accepted()` divides accepted tokens by rounds proposing that source. Acceptance consumes the suffix portion first. Effective tok/s uses all emitted tokens and wall time from draft entry through verification to `finish`. Set `neural_us_per_token` to estimate `saved_us` as the cost of filling every requested slot neurally minus measured drafting time. This estimate can be negative and defaults to disabled.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands below use the workspace's build scheduler. Omit the `oss-build-slot` prefix on other hosts.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/suffix_hybrid_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSPEC_SUFFIX_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For MSVC 19.44 use the Release build with `--config Release` and CTest with `-C Release`. Combined ASan and UBSan require GCC or Clang on a Unix host. The nine tests include exhaustive binary and seeded brute-force parity, memory bounds, allocation counting, callback errors, telemetry and replay across resets.

## Benchmark

The benchmark reports medians of five runs on 32,768-token synthetic code and log traces. It uses a 32-token query window and eight draft slots. Standalone queries probe the completed index with a separately seeded stream. The online measurement extends and queries once per incoming token. Fixed seeds are 47 and 73.

Measured on Linux x86-64, GCC 13.3 Release. Each index reserved 5,561,588 bytes.

| Trace | Extend ns/token | Query ns/token | Online extend + query ns/token |
| --- | ---: | ---: | ---: |
| Code | 65.5 | 269.3 | 333.8 |
| Log | 67.4 | 348.0 | 384.6 |

The replay simulates neural drafting at 5 µs per proposed token and verification at 8 µs per round using busy waits. Both paths use target-derived neural predictions with one deliberate error every eleven positions. Each round commits the accepted prefix and one correction or bonus token if available. Hybrid time includes index maintenance and blending. Speedup compares measured wall-clock throughput against direct neural replay. Real model speeds and acceptance rates will differ.

| Trace | Neural tok/s | Hybrid tok/s | Speedup | Suffix hits | Mean accepted suffix / neural | Estimated draft µs saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 114,025 | 833,675 | 7.31× | 97.91% | 7.62 / 5.31 | 148,224 |
| Log | 114,096 | 327,861 | 2.87× | 73.82% | 5.51 / 5.41 | 146,969 |
