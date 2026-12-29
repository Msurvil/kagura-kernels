# json-dom-arena-fast

An MIT-licensed C++20 library for strict RFC 8259 JSON. It uses only the standard
library and compiler intrinsics. Parsing and serialization are iterative.

## Use

Add the project with `add_subdirectory(json-dom-arena-fast)` and link your target
with `target_link_libraries(app PRIVATE json_arena::json_arena)`. Use a recent
GCC, Clang or MSVC with floating-point `std::from_chars` and `std::to_chars`.

```cpp
#include <json_dom_arena_fast/json.hpp>
#include <array>
#include <iostream>

int main() {
    auto result = json_arena::parse(R"({"items":[1,true,"tea"]})");
    if (!result) {
        std::cerr << "JSON error " << static_cast<int>(result.error.code)
                  << " at byte " << result.error.offset << '\n';
        return 1;
    }

    auto items = result.tape.root().find("items");
    std::cout << items.at(2).as_string() << '\n' << result.tape.dump(2) << '\n';

    std::array<char, 64> bytes{};
    auto required = items.dump(bytes);
    return required > bytes.size();
}
```

- A `JsonTape` owns contiguous 16-byte preorder nodes and a decoded UTF-8 arena.
  Each node's `next` index skips its subtree. Both buffers grow in bulk with no
  per-node allocations. `tape.parse(input, options)` reuses storage, returns a
  `ParseError` (truthy on error) and leaves an empty tape on failure. Views expire
  when the tape is replaced, moved or destroyed.
- `find` and `at` are linear and return an invalid handle on a miss. JSON null is
  a valid handle. Check `type()` before typed access. Iteration yields values,
  with `it.key()` for objects. Duplicate keys retain input order and `find` takes
  the first match.
- `dump()` is compact. A positive indent sets spaces per level. `dump(string&)`
  replaces its contents. `dump(span<char>)` writes the prefix that fits without
  a NUL terminator and returns the full byte count, even for an empty span.
- `ParseOptions` defaults to 128 nested containers and `Backend::Auto`. On x86,
  runtime CPU and OS support select AVX2 for 32-byte blocks. Short tails and
  unsupported systems use scalar code. No padding is required. Use
  `Backend::Scalar` to force scalar parsing or `-DJSON_ARENA_AVX2=OFF` to omit SIMD.
- Offsets count bytes from zero, with EOF at the input length. The parser rejects
  invalid UTF-8 and unpaired UTF-16 surrogates. Input is limited to 2³² − 1 bytes.
  Integers that fit use int64. Larger integers, fractions and exponents use
  double and may round. Out-of-range conversions report `NumberOutOfRange`
  at the number's start. Dumping preserves double tags and signed floating zero.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_json_arena

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DJSON_ARENA_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The combined ASan and UBSan option requires GCC or Clang. With Visual Studio,
use `--config Release` when building and `-C Release` with CTest. The six suites
include byte-for-byte backend comparisons and 20,000 deterministic mutations.

## Measurements

GCC 13.3, Linux x86-64, Ryzen 7 5800X, Release `-O3`. Each cell gives **MB/s**
(decimal) and **µs per document**. The benchmark reports the median of seven
16 MiB batches of synthetic chat and tool-call exchanges, reusing tape and output
capacity. Compact output is verified against the input before timing.

| Input | Parse scalar | Parse AVX2 | Compact dump |
| ---: | ---: | ---: | ---: |
| 1 KiB | 965.7 / 1.060 | 1106.0 / 0.926 | 889.5 / 1.151 |
| 32 KiB | 986.0 / 33.232 | 1089.0 / 30.090 | 905.3 / 36.194 |
| 512 KiB | 995.0 / 526.914 | 1098.4 / 477.337 | 891.8 / 587.927 |
