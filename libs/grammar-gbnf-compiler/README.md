# grammar-gbnf-compiler

An MIT-licensed C++20 library for byte-oriented GBNF constrained decoding.
It uses only the standard library. Compile a grammar once, build a vocabulary
trie once, then compute a token mask at each decoding step.

## Use

With CMake 3.20 or newer, add this directory with `add_subdirectory` and link
your target to `gbnf::gbnf`. The public API is in [gbnf.hpp](include/gbnf/gbnf.hpp).

```cpp
#include <gbnf/gbnf.hpp>
#include <array>
#include <vector>

int main() {
    auto grammar = gbnf::Grammar::compile(R"(root ::= [a-z]+ "=" [0-9]+)");
    auto state = grammar.start();
    const std::array<std::string_view, 4> tokens{"a", "=", "42", "!"};
    const gbnf::Vocabulary vocab(tokens);
    std::vector<std::uint64_t> mask(vocab.mask_words());

    if (!state.advance_token("key=")) return 1;
    auto saved = state.snapshot();
    gbnf::compute_token_mask(state, vocab, mask);
    if (mask[0] != 4) return 2;  // Only token 2 is valid.
    if (!state.advance_byte('4') || !state.can_finish()) return 3;
    state.restore(saved);
    return state.can_finish() ? 4 : 0;
}
```

- The matcher deduplicates complete parse stacks after each byte. State copies,
  snapshots and restores share immutable storage and take O(1) time. Failed
  byte and token advances leave the state unchanged.
- Mask bit `i % 64` of word `i / 64` is set if every byte of token `i` can
  advance the current state. The mask call clears all output words and leaves
  the state unchanged. Duplicate tokens keep their IDs. Empty tokens always
  pass as zero-byte prefixes. Gate an end-of-sequence token with `can_finish()`.
- The trie skips invalid subtrees and caches transitions among up to 64 states
  per call. It continues with ordinary stack simulation when the cache fills.

## Grammar and limits

Define `root` using `::=`. Rules support forward references, concatenation,
`|`, grouping, `*`, `+`, `?`, double-quoted literals, ranges such as `[a-z0-9]`,
negated classes such as `[^"\n]`, and `#` line comments. Put each declaration
on a new line. Expressions can span lines. Use `""` for the empty string.
Escapes include `\n`, `\r`, `\t`, `\"`, `\\` and `\xHH`. Classes operate on
individual bytes, including inside UTF-8 input. See the [five example grammars](examples/grammars.hpp).

`GrammarError` gives a one-based line and byte column. Compilation rejects
undefined or duplicate rules, left recursion, nullable repetition loops,
rules with no finite derivation and grouping beyond 128 levels.
`CompileOptions::max_stack_depth` defaults to 256 pending rule returns.
Tail calls use no extra slot. Over-limit branches are dropped. If no initial
branch fits, `start()` throws `std::length_error`. Highly ambiguous grammars
can still produce many distinct stacks.

## Build and test

For GCC or Clang with a single-configuration generator, run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_gbnf

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DGBNF_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

With Visual Studio, pass `--config Release` to the build and `-C Release` to
CTest. The benchmark is under `build-release/Release`. The combined sanitizer
option requires GCC or Clang.

## Benchmark

One Linux run with GCC 13.3 and `-O3` used 32,768 distinct synthetic tokens
covering all single bytes, numbers, identifiers, quoted strings and fragments.

| Grammar | Compile (µs) | Mask (µs/step) |
| --- | ---: | ---: |
| JSON object or array | 16.61 | 207.69 |
| Arithmetic | 6.45 | 63.52 |

Compile time averages 500 compilations. Mask latency averages ten passes
after warmup over 27 JSON and 20 arithmetic prefix states, excluding trie
construction and prefix preparation. Latency varies with hardware, vocabulary
and prefix.
