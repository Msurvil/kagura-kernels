# structured-json-dfa

A standalone MIT-licensed C++20 library for JSON Schema constrained decoding.
It uses only the standard library. Compile a schema and index a raw byte
vocabulary once. Byte transitions, rollback, acceptance checks and mask
generation then run without heap allocations.

## Use

Add this directory with CMake `add_subdirectory` and link
`structured-json-dfa::structured-json-dfa`. Alternatively, compile the three
`src/*.cpp` files and add `include/` to your include path.

```cpp
#include <structured_json_dfa.hpp>
#include <vector>

int main() {
    using namespace structured_json_dfa;
    const auto schema = Schema::compile(R"({
        "type":"object","properties":{"units":{"enum":["metric","imperial"]}},
        "required":["units"],"additionalProperties":false
    })");
    const std::string_view tokens[] = {"metric", "imperial", "unknown"};
    const TokenMasker masker(tokens);
    std::vector<std::uint64_t> mask(masker.word_count());

    auto state = schema.initial_state();
    if (!consume(state, R"({"units":")")) return 1;
    if (!masker.fill_mask(state, mask) || mask[0] != 0b011) return 1;

    const auto checkpoint = state;
    if (!consume(state, tokens[0])) return 1;
    state = checkpoint;
    if (!consume(state, R"(imperial"})")) return 1;
    return is_complete(state) ? 0 : 1;
}
```

- `advance_byte(state, byte)` returns an optional next snapshot. `consume` commits a chunk only on success. `allows_token` tests it without changing the state. A valid prefix can end inside a number, escape or UTF-8 sequence. Enable end-of-sequence only when `is_complete(state)` is true.
- Snapshots are trivially copyable and O(1) in input length. Keep the owning schema alive. The masker owns its index and can outlive the vocabulary. Concurrent readers can share a schema and masker with separate states and output buffers.
- Token ID `i` maps to bit `i % 64` of word `i / 64`. Duplicate tokens retain separate bits. Empty tokens are valid no-ops. Handle special tokens separately. A short buffer returns false without writes. Unused bits are zero and extra words are untouched.
- A flat prefix trie skips rejected subtrees in O(1). In free text with sufficient remaining length, a precomputed mask covers safe ASCII tokens. Traversal uses up to 513 snapshots on the stack (about 148 KiB on 64-bit builds). Tokens longer than 512 bytes throw `std::invalid_argument` during indexing.

## Schema subset

| Construct | Rules |
| --- | --- |
| Object | Closed by default. Only `additionalProperties: false` is supported. Up to 64 typed properties, any key order, optional `required`, no duplicate keys. |
| Array | One required `items` schema, optional inclusive `minItems` and `maxItems`. |
| String | Optional `minLength`, `maxLength` and string `enum`. A string enum can omit `type`. Lengths count decoded Unicode scalar values. Keys and enums match decoded values without normalization. |
| Scalars | `boolean`, `null`, `integer` and `number`. Numbers use JSON grammar without numeric conversion. Integers use lexical integer syntax, so `1.0` and `1e0` require `number`. |
| Unions | `anyOf` accepts at least one matching branch and `oneOf` exactly one. Supports distinct types, overlapping numeric types and multiple finite string enums. At most one object branch and one array branch. A general string branch must be the only string branch. |

Bounds are unsigned 64-bit integers. The compiler allows 32 nested instance
containers and a schema document depth of 128. It accepts string annotations
`title`, `description`, `$comment` and `$schema`. Invalid schemas, unsupported
keywords and unsatisfiable bounds throw `std::invalid_argument`. The decoder
rejects malformed UTF-8, unpaired surrogates and trailing non-whitespace data.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. With a multi-configuration generator
such as Visual Studio, add `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_json_dfa

cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DJSON_DFA_SANITIZE=ON -DJSON_DFA_BENCHMARK=OFF
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j2 --output-on-failure
```

## Measured mask generation

GCC 13.3, Linux, Release `-O3`, one thread. Each step writes the full mask.
The benchmark checks parity first, then reports the median of five passes
over every byte prefix of each nested tool call, including the complete document.
Construction time is excluded.

| Tool call | Token IDs | Brute force µs/step | Trie µs/step | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Weather | 32,768 | 798.24 | 13.23 | 60.36× |
| Weather | 65,536 | 1,600.12 | 16.76 | 95.46× |
| Search | 32,768 | 870.94 | 12.79 | 68.11× |
| Search | 65,536 | 1,507.64 | 14.83 | 101.68× |

The deterministic synthetic vocabulary mixes byte fallback, JSON fragments,
numbers and mostly ASCII word pieces sampled with replacement. Results depend
on prefix sharing, string length limits, vocabulary composition and hardware.
