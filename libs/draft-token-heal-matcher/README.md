# draft-token-heal-matcher

A standalone MIT C++20 library for healing byte-level BPE boundaries during speculative decoding. It accepts a vocabulary indexed by token ID. All lengths and offsets count raw bytes, including NULs, whitespace and partial UTF-8 sequences. There are no external dependencies.

## Example

Link the CMake target `token_heal::matcher` after adding this directory with `add_subdirectory`.

```cpp
#include <token_heal/reconciler.hpp>
#include <array>
#include <cassert>

int main() {
    const token_heal::Vocabulary vocab({"Say", " he", "ll", "o", " hello"});
    token_heal::SpeculativeHealReconciler matcher(vocab, 128, 32);
    const std::array<token_heal::TokenId, 2> prompt{0, 1}, draft{2, 3};

    const auto plan = matcher.prepare(prompt, 1);
    assert(plan.prefix_bytes == " he");
    assert(token_heal::mask_contains(plan.mask, 4));

    const auto result = matcher.heal(prompt, draft, 1);
    assert(result && result->exact_match);
    assert(result->reconciled_tokens.size() == 2 && result->reconciled_tokens[1] == 4);
    assert(result->rollback_token == 1 && result->rollback_byte() == 3);
    assert(result->matched_draft_tokens == 2);

    std::array<token_heal::MaskWord, 1> mask{};
    matcher.write_step_mask(0, mask);
    assert(token_heal::mask_contains(mask, 4));
}
```

Both draft steps match the expected bytes. The new token `" hello"` starts three bytes before the seam, so only `"Say"` can stay in the token cache. Reuse IDs before `rollback_token` and replay the remaining reconciled IDs.

## Matching contract

- `find_all_extensions(prefix)` returns a borrowed range of all IDs starting with the prefix, including exact matches. Results sort by unsigned bytes, then by ID. `write_prefix_mask` writes the same set to exactly `vocab.mask_words()` 64-bit words. ID `i` uses bit `i % 64` of word `i / 64`.
- `prepare(prompt, rewind)` concatenates exactly the last 0, 1 or 2 prompt pieces. Apply its prefix mask to the first sample. An empty set means the requested prefix has no extension. The caller can explicitly retry a shorter rewind.
- `heal(prompt, draft, rewind)` uses the decoded draft as the expected continuation. `reconcile(prompt, draft, verified_suffix, rewind)` accepts independent bytes beginning **after** the original prompt. Both encode the rewound prefix plus continuation. The first piece must cover the entire prefix. With no merge ranks supplied, the longest piece that leaves an encodable suffix wins at each step, breaking ties by lowest ID.
- `verify(prompt, draft, verified_window, rewind)` preserves the verifier's exact token IDs, beginning **at the rewind point**. Use this for a tokenizer with its own merge rules. All three calls return the full sequence including the retained prompt. An impossible segmentation or incompatible verifier prefix returns `std::nullopt`. A draft disagreement still returns a reconciliation.
- `write_step_mask(step, out)` uses the latest successful result. Step zero is the first window token. It lists every ID matching the bytes at that step that leaves an encodable suffix and respects the rewind constraint. Empty pieces are valid literal matches wherever the required prefix is empty or already covered. Byte-driven encoding always advances. A sampling loop that requires progress should filter empty pieces.
- `matched_bytes` counts the common continuation prefix. `matched_draft_tokens` counts complete draft steps within it. `exact_match` requires equal bytes and equal lengths. `rollback_token` is the longest common ID prefix length of prompt plus draft and the actual output, including when duplicate IDs decode identically.
- `token_offsets` contains absolute byte starts and the final length. `draft_boundaries[0]` is the original seam. Entry `i` maps the end of draft step `i` to an absolute byte offset, output token index and offset within that token. Exact boundaries skip empty pieces to the right, the end maps one past the last ID, and positions beyond the first mismatch use `DraftBoundary::unmatched`.

## Storage and errors

Keep the vocabulary alive and unchanged. Use one workspace per concurrent caller. Constructor capacities bound the window bytes (rewound bytes plus continuation) and the token count of each of the prompt, draft and full output. Normal calls, including an impossible match, allocate no heap memory. Copy borrowed results before the next `prepare`, `heal`, `reconcile` or `verify` if needed later. The previous token span can be passed directly into that next call.

Invalid rewind counts and mask sizes throw `std::invalid_argument`. Invalid token IDs and unavailable mask steps throw `std::out_of_range`. Capacity overflow throws `std::length_error`.

The trie stores contiguous child ranges and a single sorted ID array. Lookup binary-searches at most 256 children per byte. Mask construction additionally clears the words and visits the matching IDs. Backward reachability takes at most O(window bytes × longest piece length) trie transitions. Step masks are computed on demand.

## Build and verify

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/token_heal_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTOKEN_HEAL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

`oss-build-slot` schedules builds in this workspace. Omit that prefix elsewhere. For multi-configuration generators select `--config Release` when building and `-C Release` when testing. The sanitizer option uses GCC or Clang on Linux.

The nine CTests include a recursive segmentation and mask oracle, a heap allocation counter, and 7,200 seeded synthetic vocabularies with three decode comparisons each. They also check rollback minimality, offsets and partial draft matches.

## Release benchmark

The benchmark builds 65,536 pieces from single bytes and successive merges. It reports medians over five rounds with 131,072 operations per timed query loop. Prefix masks cover 1–4 bytes equally. Each heal rewinds two prompt tokens and reconciles eight draft steps. Input generation and workspace allocation are outside the timed loops.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3.0 in Release mode. Timings vary with hardware and load.

| Measurement | Median |
| --- | ---: |
| Trie build | 8.163 ms |
| Prefix-mask query | 0.353 µs |
| Healing throughput | 0.925 million windows/s |
| Draft throughput | 7.399 million tokens/s |

The run produced checksum `210607633909753536`.
