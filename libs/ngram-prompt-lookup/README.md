# ngram-prompt-lookup

A zero-dependency C++20 library for model-free speculative decoding, under the
[MIT license](LICENSE). It proposes tokens from the prompt and generated history.
The caller verifies them with the target model.

## Use

Add this directory with CMake's `add_subdirectory` and link `ngram::prompt_lookup`.
The library uses only the standard library and targets GCC, Clang and MSVC.

```cpp
#include <ngram/prompt_lookup.hpp>
#include <array>

int main() {
    ngram::PromptLookup index({.min_ngram = 2, .max_ngram = 6, .draft_len = 4, .top_m = 3});
    index.reserve(8192);
    constexpr std::array<ngram::Token, 8> prompt{7, 8, 1, 2, 3, 4, 7, 8};
    if (!index.append(prompt)) return 1;

    const auto tree = index.propose_top();  // optional ranked alternatives
    if (tree.candidates.empty()) return 1;
    const auto draft = index.propose();    // [1, 2, 3, 4]
    const auto checkpoint = index.size();
    if (!index.append(draft.tokens)) return 1;
    return index.rollback(checkpoint + 2) ? 0 : 1;  // verifier accepted two
}
```

- Reserve once for the prompt, output and tentative tokens. Growing preserves history.
  Append, lookup, ranking and rollback allocate nothing after reservation. An oversized
  append or a rollback past the end returns `false` without changes. `truncate` is an
  alias for `rollback`. `clear()` keeps capacity.
- `propose()` finds the longest suffix with a previous occurrence followed by at
  least one token. Defaults are orders 2–6, `draft_len = 8`, newest match first.
  Set `prefer_recent = false` for oldest first. Overlap is allowed. Drafts stop at
  the live end of history. A miss has `ngram == 0` and an empty token span.
- Set `top_m > 0` to enable `propose_top()`. It ranks distinct complete drafts
  (including their lengths) by count, breaking ties by preferred source position.
  `propose_top(ngram::GroupBy::next_token)` groups by the first token and returns
  the preferred example for each group. Each candidate's `leaf` indexes a shared
  prefix tree. Follow `parent` back to `ngram::no_parent` to recover the path in reverse.
- Views borrow storage until mutation. Another `propose_top()` replaces the tree.
  Use one index per stream and synchronize mutations.

## Bounds and matching

A rolling polynomial hash selects a chain per suffix length. Each entry points to
the token following an occurrence. Exact token comparisons resolve collisions.
Popping a token restores the previous heads, including for colliding keys.

Orders must satisfy `1 <= min_ngram <= max_ngram <= 64` and draft length must be
positive. Positions use 32 bits. With `w` configured orders, append and rollback
cost O(w) per token, constant for fixed settings. At a power-of-two capacity the
base index uses about `12 + 8w` bytes per token. Tree mode adds grouping space
linear in the probe limit and up to `top_m * draft_len` nodes.

By default `max_chain_probes = 0` gives exact results. A search can visit the
whole history, especially when counting repeated matches. A positive limit caps
entries inspected **per order**, including collisions. It can miss older matches
or change counts. Every returned continuation still comes from a verified match.

## Build and check

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_ngram_lookup

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measured performance

Local Linux run, GCC 13.3, `-O3 -DNDEBUG`, default single draft. Values are medians
of seven runs. Each run times 262,144 single-token appends and 4,096 proposals
in batches of 16 independent histories. Suffix changes are outside proposal timing.
Code-edit repeats and edits statements. Prose mixes common words, rare words and
reused phrases. Both are synthetic and include misses. One k is 1,024 tokens.

| Context | Code ns/token | Code ns/propose | Prose ns/token | Prose ns/propose |
|---:|---:|---:|---:|---:|
| 1k | 10.8 | 106.6 | 11.1 | 129.9 |
| 8k | 11.5 | 129.1 | 11.7 | 143.7 |
| 32k | 13.0 | 186.6 | 14.2 | 285.7 |
| 128k | 13.9 | 297.9 | 15.4 | 514.6 |
