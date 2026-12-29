# utf8-unicode-normalizer

MIT-licensed C++20 static library with no third-party dependencies.
It validates and repairs UTF-8, iterates scalar values, splits text into borrowed
spans, and maps arbitrary bytes to the GPT-2 byte alphabet. Canonical Unicode
normalization (NFC/NFKC) is outside its scope.

## Using the library

With the source tree in `utf8-unicode-normalizer/`, add these lines to your CMake project.

```cmake
add_subdirectory(utf8-unicode-normalizer)
target_link_libraries(app PRIVATE utf8::normalizer)
```

```cpp
#include <utf8_unicode_normalizer.hpp>
#include <iostream>

int main() {
    constexpr std::string_view text = "We're 42!";
    const auto result = utf8::validate_utf8(text);
    if (!result.valid) {
        std::cerr << "Invalid UTF-8 at byte " << result.first_error_offset << '\n';
        return 1;
    }
    utf8::pretokenize_scan(text, [](std::string_view span) {
        std::cout << '[' << span << ']';
    });
    // [We]['re][ ][42][!]
}
```

- `validate_utf8` reports the zero-based start of the first malformed sequence, or
  `std::string_view::npos` on success. The optional second argument selects
  `Backend::Auto`, `Scalar`, or `AVX2`. Runtime CPU and OS checks gate AVX2.
  Unsupported requests use the scalar DFA. `active_backend()` reports the automatic choice.
- `decode_utf8(view)` returns `{codepoint, width, valid}` for the first scalar. Errors
  consume one Unicode maximal subpart and yield U+FFFD. Empty input has width zero.
  `encode_utf8(cp, buffer)` takes a four-byte char array and returns zero for invalid scalars.
  `for_each_codepoint(validated_view, callback)` requires valid input and uses
  branchless width decoding with a bounded tail.
- `utf8_sanitize_lossy(view, callback)` streams valid spans and U+FFFD replacements.
  The one-argument overload returns an owning `std::string` and may allocate.
  The streaming APIs, validation, codecs, and tables allocate no heap memory internally.
- `pretokenize_scan` accepts a span callback or `(TokenKind, std::string_view)`.
  Keep the input alive while using its spans. Runs cover ASCII letters, ASCII
  digits, common CJK ranges (Han, kana, Bopomofo, Hangul), Unicode whitespace,
  ASCII symbols and common Unicode punctuation, and remaining bytes (`Other`).
  Each English contraction suffix (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`) forms a
  separate span, ignoring ASCII case and accepting U+2019. A following ASCII letter
  prevents a suffix match. Concatenation preserves every byte, including malformed input.
- `byte_to_unicode[byte]` and `unicode_to_byte[cp]` are constexpr 256-entry tables.
  Use an unsigned byte index. The inverse returns −1 outside the alphabet.

## Build and check

Use CMake 3.21+ and a C++20 compiler. GCC/Clang Release builds use `-O3`.
MSVC uses `/arch:AVX2` only for the SIMD file. Set `-DUTF8_ENABLE_AVX2=OFF`
for a scalar-only build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_utf8

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUTF8_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

## Measurements

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, `-O3`. Median of five single-threaded
samples of at least 40 ms each on repeated ~1 MiB synthetic inputs. Rates use
decimal units. Splitting counts spans and iteration sums codepoints.

| Payload | Scalar GB/s | AVX2 GB/s | Split MB/s | Iterate MB/s |
| --- | ---: | ---: | ---: | ---: |
| ASCII | 2.06 | 49.69 | 1221.31 | 365.31 |
| Mixed code | 2.07 | 11.25 | 925.01 | 438.53 |
| CJK + emoji | 1.44 | 10.35 | 494.00 | 1115.34 |

All six CTest suites passed in GCC Release, Clang 18 scalar-only Release, and
Clang 18 ASan + UBSan builds. The 20,000-buffer fuzz test took 0.17 s in GCC
Release and 0.45 s under sanitizers. MSVC was not tested on this host.
