# data-traj-quality-packer

A standalone MIT C++20 library for scoring tokenized coding conversations, rejecting outliers and packing accepted documents into fixed-length training sequences. It needs only the standard library.

## Streaming API

Link the CMake target `traj_packer::traj_packer`. Implement the three synchronous callbacks to write the two decision streams and the packed bins.

```cpp
#include "traj_packer/pipeline.hpp"
#include <array>
#include <iostream>
#include <numeric>

namespace tp = traj_packer;

struct Output final : tp::Sink {
    void accepted(const tp::Trajectory& t, tp::Score score) override {
        std::cout << "accepted " << t.id << ' ' << score.quality_bp() << '\n';
    }
    void rejected(const tp::Trajectory& t, tp::Score score) override {
        std::cout << "rejected " << t.id << ' '
                  << static_cast<std::uint32_t>(score.reasons) << '\n';
    }
    void packed(const tp::PackedBin& bin) override {
        std::cout << "packed tokens " << bin.cu_seqlens.back() << '\n';
    }
};

int main() {
    Output out;
    tp::Config config;
    config.policy.context = 4096;
    config.window_size = 1024;
    tp::Pipeline pipeline(config, out);
    std::array<tp::Token, 24> ids{};
    std::iota(ids.begin(), ids.end(), 1u);
    const std::array turns{tp::Turn{tp::Role::user, 0, 8},
                           tp::Turn{tp::Role::assistant, 8, 24}};
    const std::array code{tp::CodeBlock{10, 20}};
    const std::array tests{tp::Outcome::passed};
    pipeline.push({42, turns, code, tests, ids});
    const auto audit = pipeline.finish();
    std::cout << audit.json() << audit.markdown();
    return 0;
}
```

Each `push` calls exactly one decision callback. Only accepted tokens and their loss flags enter the window. Callers can reuse input storage on return. Copy any callback spans you need to retain. Use one pipeline per stream, keep the sink alive and avoid reentry. A callback exception propagates and closes the pipeline to prevent duplicate delivery. Call `finish()` to drain the last window. Repeated calls return the same audit.

## Scoring

`Scorer::evaluate` returns four dimensions in basis points (10,000 = 100%). The overall score is the truncated mean of structure, verification, novelty (10,000 minus repetition) and length. Acceptance requires an empty reason mask. Every applicable bit contributes to the audit histogram.

| Dimension | Default rule | Rejection bits in ascending order |
|---|---|---|
| Structure | Nonempty half-open token ranges partition the input. Optional opening system turn, then user and assistant, with further user/assistant exchanges or tool results after an assistant. At least one ordered, nonoverlapping code range must lie wholly in an assistant turn. | 0 `bad_turns`, 1 `missing_code`, 2 `bad_code` |
| Verification | At least one executed test and ≥80% passed. Skipped tests are excluded. | 3 `no_tests`, 4 `bad_outcome`, 5 `low_pass_rate` |
| Repetition | At most 30% of overlapping assistant four-token sequences have appeared earlier in the record. Sequences never cross turns. A record with no four-grams has zero repetition. | 6 `repetition` |
| Length | 16 through the context length, inclusive. | 7 `too_short`, 8 `too_long` |

Structure and length score either zero or 10,000. Verification and repetition use truncated ratios for display and exact threshold comparisons. Malformed turns prevent code ownership checks. Repetition is unavailable for malformed turns or oversized records and contributes zero novelty in that case. Change `Policy::min_tokens`, `min_pass_bp` and `max_repeat_bp` to tune rejection.

## Packing and attention

Choose 4,096, 8,192, 16,384 or 32,768 tokens per bin. Each window of accepted records undergoes First-Fit Decreasing (FFD). Longer documents go first, ties follow input order, and a segment tree locates the earliest bin with enough space. Planning takes O(N log N) time and O(N) space for N documents. To get global FFD, set the window to cover the accepted corpus. Smaller windows bound memory and may increase padding.

The pipeline reserves up to five bytes per window token slot plus document metadata and one output bin. Scoring uses 128 KiB of stack scratch. Normal pushes and finalization perform no heap allocations after construction with a nonallocating sink. Formatting reports allocates strings.

- `input_ids` preserves every accepted token once. Documents are never split or truncated. Padding uses `Config::pad_id`.
- `position_ids` resets to zero per document. `loss_mask` is one at assistant token positions. Both are zero on padding.
- `doc_ids` indexes `documents` within the bin. Each entry identifies the original ID and zero-based input index, including rejected rows in the numbering. Padding has ID −1.
- `cu_seqlens` begins at zero and ends at the real token count. Consecutive entries delimit one document. `can_attend(query, key)` permits only real tokens in the same document with `key <= query`. It rejects padding and out-of-range indices without a dense quadratic mask.

Utilization is real tokens divided by all packed slots. Padding savings compares removed padding with the padding needed for one full context per accepted record. Zero denominators report 0%. **The >98% utilization target depends on document lengths.** For example, 2,049-token documents each require a separate 4,096-token bin. The pipeline preserves those documents and reports the resulting 50.02% utilization.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands below use this workspace's build scheduler. Omit the `oss-build-slot` prefix on a standalone machine. The sanitizer option requires GCC or Clang on Unix. For MSVC 19.44 use a Release configuration without that option.

```sh
oss-build-slot cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/traj_packer_bench

oss-build-slot cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DTRAJ_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The nine tests cover scoring, structure, parity with linear FFD, exhaustive attention pairs, stream separation and conservation, context boundaries, exact reports, allocation counts and utilization.

## Measured benchmark

One Linux x86-64 Release run with GCC 13.3 processed 65,536 four-turn inputs using seed 41729, context 4,096 and windows of 2,048 accepted records. The generator draws lengths from 64 to 1,600 and injects failed tests, missing code, loops and short records. Timing includes generation, scoring, packing, the final flush and per-token output verification. Initialization and report formatting are excluded.

| Metric | Result |
|---|---:|
| Input throughput | 388,013 trajectories/s |
| Elapsed | 0.169 s |
| Median / p95 latency per 2,048 inputs | 5.277 / 6.797 ms |
| Accepted / rejected | 52,428 / 13,108 |
| Accepted tokens / bins | 43,721,860 / 10,690 |
| Packing utilization | 99.853% |
| Padding saved | 99.96% |

The benchmark exits unsuccessfully on unexpected decisions, missing or duplicate documents, mismatched tokens or utilization at or below 98%. Counts are deterministic. Timing varies by host and load.
