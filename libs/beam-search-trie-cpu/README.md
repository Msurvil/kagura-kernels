# beam-search-trie-cpu

A deterministic C++20 beam search decoder with no third-party dependencies.
The [MIT-licensed](LICENSE) library supports GCC, Clang and MSVC. Construction
allocates the state once. Valid steps, result access, reconstruction and reset
use no heap allocations.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_beam_search
```

For ASan and UBSan on Linux with Clang or GCC, use a separate build directory.

```sh
cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g" -DBEAM_SEARCH_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Decode

Use `add_subdirectory(beam-search-trie-cpu)` and link `beam_search::beam_search`.
The initial live set contains one empty prefix. This example forks the root
into two live beams, then finishes both using sparse rows.

```cpp
#include <beam_search_trie_cpu/beam_search.hpp>
#include <array>

int main() {
    using namespace beam_search;
    BeamSearchState state({.beam_width = 2, .max_steps = 8, .max_finished = 2,
                           .eos_token = 2, .alpha = 0.6, .no_repeat_ngram_size = 3});
    const auto update = state.step(std::array{-0.5f, -1.5f, -2.5f}, 3);
    // Both children fork cache slot 0. Append next_token[b] to each new slot.
    if (update.parent_beam_idx.size() != 2) return 1;

    const std::array<Candidate, 2> endings{{{2, -0.2f}, {2, -0.5f}}};
    state.step_topk(endings, 1);
    std::array<Token, 8> out{};
    const auto n = state.reconstruct_sequence(state.finished().front().id, out);
    return state.should_stop() && n == 2 && out[0] == 0 && out[1] == 2 ? 0 : 1;
}
```

- Supply one row per live slot or a full batch of `B = beam_width` rows.
  Inactive trailing rows are ignored. Dense columns are token IDs. Sparse rows
  accept `1 <= k <= 2B` entries in any order and keep the maximum per token.
  Selection is exact over supplied candidates. Pruning can omit EOS or leave
  fewer than B legal extensions after n-gram blocking.
- Use nonpositive float log probabilities and mask tokens with negative infinity.
  Bad shapes, NaNs and positive scores throw `std::invalid_argument` before
  the state advances. Set `no_repeat_ngram_size` to zero to disable blocking.
- For B > 1, each eligible EOS competes for the bounded finished pool separately.
  Live beams rank by descending cumulative log probability (double), then lower
  parent slot, then lower token ID. Width one takes the greedy argmax including EOS.
- Finished hypotheses rank by `log_prob / ((5 + L) / 6)^alpha`, counting EOS
  in L. Ties favor earlier completions, then lower parent slots. For finite
  `alpha >= 0`, the best live sum divided by the penalty at `max_steps` bounds
  every future score. A full pool stops search when its worst score meets or
  beats that bound. Exhaustion or reaching the horizon also stops search.
  Further steps return empty views. Unfinished paths remain in `live()` at the limit.
- For each new slot b, fork **the previous** slot `parent_beam_idx[b]` and append
  `next_token[b]`. Views expire on the next step or reset. IDs survive pruning
  until `reset()`. Reconstruction follows parent links into caller storage in O(L).
  The arena reserves at most `1 + 2 * B * max_steps` nodes with 32-bit IDs.
  All capacities must be positive.

## Measured performance

Median microseconds per step on Linux x86-64, GCC 13.3, Release `-O3`,
vocabulary 32,768. Each of seven samples uses 64 full-width steps over eight
rotating batches, with 32 repetitions for sparse input. EOS is masked and
blocking disabled. Timing excludes root expansion and candidate preparation.
The benchmark checks parent and token parity before timing.

| Beam width | Full rows (µs/step) | Pre-pruned top-2B (µs/step) |
| ---: | ---: | ---: |
| 4 | 84.94 | 0.23 |
| 8 | 170.52 | 0.79 |
| 16 | 342.20 | 3.57 |

The 1,000-episode randomized test took 0.02 s in Release. The allocation test
counted zero C++ heap allocations over 256 steps with trigram blocking.
