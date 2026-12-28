# bpe-fast-trie

A zero-dependency C++20 byte-level BPE encoder and incremental UTF-8 decoder
under the [MIT license](LICENSE). Add this directory with `add_subdirectory`
and link `bpe::fast_trie`, or compile `src/bpe_fast_trie.cpp` with `include/`
on the header search path.

## Example

```cpp
#include <bpe_fast_trie.hpp>
#include <array>
#include <string>
#include <vector>

int main() {
    std::array<char, 256> bytes{};
    std::array<bpe::Token, 258> vocab{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>(i);
        vocab[i] = {std::string_view(&bytes[i], 1)};
    }
    vocab[256] = {"hi"};
    vocab[257] = {"<end>", true};
    const std::array rules{bpe::Merge{'h', 'i', 256, 0}};
    const bpe::Tokenizer tokenizer(vocab, rules);

    const std::string_view input = "hi<end>";
    bpe::Scratch scratch;
    std::vector<bpe::TokenId> ids;
    scratch.reserve(input.size());
    ids.reserve(input.size());
    tokenizer.encode(input, ids, scratch);  // 256, 257

    std::string raw, text;
    raw.reserve(input.size());
    text.reserve(input.size());
    tokenizer.decode_bytes(ids, raw);
    bpe::StreamDecoder decoder(tokenizer, true);  // skip specials
    for (auto id : ids) decoder.push(id, text);
    decoder.flush(text);
    return raw == input && text == "hi" ? 0 : 1;
}
```

## Model and buffers

- IDs are vocabulary positions. Supply all 256 ordinary bytes in any order.
  Tokens must be nonempty and unique within each class (ordinary or special).
  Construction copies the bytes into a flat pool. Input views may then expire.
- A merge is `{left, right, result, rank}`. Each ordered pair occurs once.
  All three IDs must be ordinary, and the result must concatenate the operands.
  Malformed models throw `std::invalid_argument`. Invalid decode IDs throw
  `std::out_of_range`. Input lengths and byte pool offsets use 32 bits.
- The double-array trie provides exact ordinary lookup (`piece_id`, absent = -1)
  and left-to-right longest special matching. Specials form merge boundaries.
  Other bytes start as singletons. A flat pair table and indexed min-heap select
  the lowest rank, breaking ties leftmost. Each merge updates only neighboring
  pairs in an intrusive list. The merge phase takes O(n log n) time with
  expected constant-time hash lookups and O(n) scratch space.
- `encode` and `decode_bytes` replace their output. The latter preserves every
  byte, including malformed UTF-8, unless special skipping is requested.
  Reserve scratch and IDs for the largest input in bytes and string outputs for
  the decoded size to avoid hot-path allocations. Buffers grow on demand.
- `StreamDecoder` appends valid UTF-8 immediately. It holds an incomplete
  scalar between pushes, emits U+FFFD per malformed maximal subpart, and
  replaces a trailing incomplete sequence once on `flush`. Skipped specials
  leave pending bytes intact. `reset` discards them. For allocation-free output,
  pass a callback taking `std::string_view` to both `push` and `flush`. Each
  view lives only for the callback. Replacements can expand the output to
  three times the input byte count.
- Share a const tokenizer across threads. Give each stream its own decoder,
  scratch and output buffers. Keep the tokenizer alive throughout decoding.

## Build and verify

Requires CMake 3.21+ and a C++20 compiler. The following single-configuration
commands use GCC or Clang. For MSVC, select Release with `--config Release`
and run CTest with `-C Release`.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG"
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_bpe_trie

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBPE_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j2 --output-on-failure
```

The suite compares 10,000 deterministic inputs across four synthetic models
against a quadratic encoder. It also checks binary fidelity, special priority,
UTF-8 recovery and zero ordinary heap allocations with reserved buffers.

## Benchmark

One x86-64 Linux run with GCC 13.3 and `-O3`. Each row uses a roughly 32 KiB
synthetic document and the same 32,000-entry vocabulary. Times are medians of
five calibrated samples after warm-up. Decode includes appending chunks to a
reserved string. Model construction and round-trip checks are untimed.
Throughput uses decimal units. Results depend on hardware and input.

| Workload | Encode MB/s | Encode M tokens/s | Decode ns/token |
|---|---:|---:|---:|
| Prose | 27.46 | 13.96 | 4.88 |
| Code | 29.98 | 18.41 | 4.99 |
| CJK | 28.95 | 14.40 | 7.56 |
