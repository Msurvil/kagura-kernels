# tokenizer-unigram-viterbi

A dependency-free C++20 Unigram tokenizer under the [MIT license](LICENSE).
It takes scored byte strings directly and preserves whitespace, embedded NULs,
UTF-8 and arbitrary binary data. No text normalization or model file is required.

## Use

Add the project with `add_subdirectory(tokenizer-unigram-viterbi)` and link
`unigram::unigram`. The public interface is in [unigram.hpp](include/unigram/unigram.hpp).

```cpp
#include <unigram/unigram.hpp>

int main() {
    const unigram::PieceTrie model({{"a", -1.0F}, {"b", -1.0F}, {"ab", -1.5F}});
    const std::string input = "abab!";
    unigram::ViterbiScratch scratch(input.size());
    auto ids = unigram::encode_viterbi(model, input, scratch);
    auto text = model.decode(ids);

    std::mt19937_64 rng(42);
    auto sample = unigram::encode_sample(model, input, rng, 0.5);
    auto top = unigram::encode_nbest(model, input, 3);
    return text == input && model.decode(sample) == input && top.size() == 3 ? 0 : 1;
}
```

- Vocabulary indices are token IDs. Supply unique, nonempty strings and finite
  `float` log scores. Labels `<0x00>` through `<0xFF>` use uppercase hex digits.
  Missing byte labels are appended in byte order with a configurable score (default −20).
  At each offset, `for_each_match` returns all ordinary matches in increasing length
  and supplies a fallback if the ordinary one-byte piece is absent.
- **Viterbi** sums scores in `double`. Ties prefer the longer final piece, then apply
  the same rule to the prefix. Lookup costs O(L) per offset for maximum piece length L.
  Reserve scratch for the input byte count before encoding. A successful call allocates
  nothing and returns a span valid until scratch reuse, growth or destruction.
  Insufficient capacity throws `std::length_error`. Threads can share a const trie
  with separate scratch buffers and random engines.
- **Sampling** uses forward log-sum-exp and backward sampling over all paths by
  default. Weights are proportional to `exp(alpha * path_score)`. Inverse temperature
  `alpha` defaults to 1, zero samples uniformly, and positive infinity selects Viterbi.
  Negative values and NaN are rejected. Seed the engine to reproduce a sequence.
- **N-best** returns up to N ranked paths and their scores. Pass a positive fifth
  argument to `encode_sample` to restrict the draw to that many best paths.
  These APIs allocate their results. Full sampling stores one edge per match,
  while ranked decoding retains at most N backpointers per byte offset.

## Build and test

Use CMake 3.20+ and a C++20 compiler. For multi-configuration generators such as
Visual Studio, add `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_unigram

# GCC or Clang with ASan and UBSan
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUNIGRAM_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measurements

Single-threaded GCC 13.3, Linux x86-64, Release `-O3`. The benchmark builds a
32,000-piece vocabulary including byte fallbacks from separate synthetic text.
Each rate is the median of five batches of four encodes on a 256 KiB input.
Timing excludes model construction, scratch allocation and the warm-up round trip.

| Input | Tokens per encode | MB/s | M tokens/s |
| --- | ---: | ---: | ---: |
| Synthetic prose | 44,476 | 56.64 | 9.61 |
| Synthetic code | 88,576 | 41.80 | 14.12 |

The Release tests measured zero allocations across 1,000 Viterbi calls and
0.02 s for 5,000 randomized inputs. Results depend on the machine and vocabulary.
