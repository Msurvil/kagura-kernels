# serve-json-schema-dfa

A standalone C++20 static library for constrained JSON decoding. Compile a schema once, then use a copyable state to validate bytes or mask a vocabulary. The only runtime dependency is the C++ standard library. Licensed under MIT.

## Decode a token sequence

Link the CMake target `serve_json::dfa`. Token IDs are zero-based indices into the vocabulary.

```cpp
#include <serve_json/token_mask.hpp>

int main() {
    auto dfa = serve_json::Dfa::compile(R"({
        "type":"object", "properties":{"color":{"enum":["red","blue"]}},
        "required":["color"], "additionalProperties":false
    })");
    serve_json::TokenMaskEngine engine(dfa, {"{\"color\":\"", "red", "green", "\"}"});
    auto state = engine.start();
    std::vector<std::uint64_t> mask(engine.mask_words());

    for (unsigned id : {0u, 1u, 3u}) {
        engine.compute_mask(state, mask);
        if (((mask[id / 64] >> (id % 64)) & 1) == 0) return 1;
        if (!engine.advance_token(state, id)) return 1;
    }
    if (!engine.accepting(state)) return 1;
    return 0;
}
```

Each bit is set exactly when the token's entire byte string advances the automaton. Tokens can cross delimiters or split a UTF-8 sequence, JSON escape, literal or number. **Enable end-of-sequence only when `accepting(state)` is true.** A valid prefix can still require more bytes. The mask considers byte-level continuations, so include byte fallback tokens if the vocabulary must be able to finish every prefix. Empty tokens leave the state unchanged. Duplicate strings retain each ID.

- `Dfa::accepts` tests a complete document. `next_bytes` returns a 256-bit set. `advance`, `advance_byte` and `advance_token` return false on rejection and preserve the original state.
- `compute_mask` overwrites the output, zeroing padding and surplus words. Supply at least `mask_words()` words and a state from the same compiled schema. Invalid arguments throw `std::invalid_argument`.
- A compressed vocabulary trie shares prefix work. A four-way cache compares complete active states before reusing a mask. Its capacity defaults to 256 entries. Pass zero as the third constructor argument to disable caching. A valid call allocates no heap memory, including on misses. Each engine owns its workspace and accepts 1 to 65,536 tokens. Share immutable `Dfa` copies across threads and use a separate engine per concurrent decoder.

## Supported schema language

The compiler parses schema JSON into a tree and emits deterministic byte transitions with a bounded container stack. A state includes property bitsets, the active string automaton, partial Unicode bytes or escapes, and number syntax. Within the limits below, a complete accepted sequence is one schema-valid JSON value with optional surrounding JSON whitespace.

| Construct | Behavior |
| --- | --- |
| `object` | `properties` in any order, `required` and boolean or schema-valued `additionalProperties` (default true). Names in `properties` or `required` may occur once. Unlisted names are checked independently and their history is not stored. |
| `array` | One `items` schema for every element, default true. Empty arrays are valid. |
| `string` | Optional nonempty string `enum` and `pattern` constraints intersect. Keys and values compare decoded Unicode scalar values. UTF-8 must be well formed and escaped surrogates must be paired. |
| `integer`, `number` | JSON decimal syntax including signs, fractions and exponents. Integer tests use exact decimal placement, so `1.20e1` qualifies and `1.20e0` fails. |
| `boolean`, `null` | Exact lowercase literals. |

A missing `type` lets each keyword apply to its own JSON type. A string enum requires a string. `{}` and `true` allow any value. `false` disables a subschema. `title`, `description`, `default`, `examples`, `$id`, `$schema` and `$comment` are annotations. Unsupported keywords, incompatible explicit types, malformed schemas and impossible roots raise `serve_json::SchemaError`.

Patterns search anywhere unless anchored with `^` or `$`. Supported syntax includes literals, `.`, classes and ranges, negation, alternation, grouping, `(?:...)`, `?`, `*`, `+`, counted repetition, `\d`, `\w`, `\s` and their complements, control escapes, `\xHH` and `\uHHHH`. Matching uses Unicode scalars and ASCII word and digit classes. Lookaround and backreferences are unsupported. The compiler determinizes the expression and removes paths that cannot reach a match.

Limits are 64 open containers, 256 named keys per object schema and 160 levels of schema JSON. Patterns allow 4,096 scalars, 64 nested groups, repetition bounds up to 1,024 and up to 4,096 states per compilation stage. A work limit also guards against excessive pattern expansion.

## Build and verify

Use a C++20 compiler and CMake 3.20 or newer. The repository runner uses `oss-build-slot` for scheduling. Omit that prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSERVE_JSON_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
./build-rel/schema_dfa_bench
```

The combined sanitizer option targets Linux GCC and Clang. For a multi-configuration build on Windows, select `--config Release` when building and `-C Release` when running CTest.

## Benchmark

The benchmark uses 32,768 synthetic byte and text tokens with seed `0x5eed`. Compilation averages 200 iterations. Setup times one engine construction with a prepared vocabulary. Mask latency is the median of seven batches replaying precomputed decoding states, with one check of the chosen bit per step. Uncached batches disable the cache. Warm batches repeat a trace after one priming pass with 256 entries. Results depend on the workload and host.

Measured on Linux in the GCC 13.3 Release build. Latencies are microseconds per mask over 32,768 tokens.

| Schema | Steps | Compile (ms) | Engine setup (ms) | Uncached (µs) | Warm (µs) | Warm masks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tool call | 32 | 0.0089 | 6.7648 | 152.9331 | 0.0731 | 13,673,482 |
| Record extraction | 65 | 0.0164 | 6.6811 | 186.8125 | 0.0932 | 10,731,667 |
