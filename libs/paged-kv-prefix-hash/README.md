# paged-kv-prefix-hash

A zero-dependency C++20 library for deduplicating full KV-cache pages. The
non-cryptographic 128-bit hash chains a parent digest, 16, 32 or 64 unsigned
32-bit token IDs, and an optional 64-bit salt such as a LoRA ID. The fixed-size
Robin Hood index verifies every candidate and uses backward-shift deletion.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_prefix_hash
```

Use CMake 3.21+ and a C++20 compiler. With multi-configuration generators, add
`--config Release` to the build and `-C Release` to CTest. To embed, use
`add_subdirectory(paged-kv-prefix-hash)` and link `paged_kv::prefix_hash`.

## Use

```cpp
#include <paged_kv/prefix_hash.hpp>
#include <array>

int main() {
    using namespace paged_kv;
    PrefixHashIndex index(4096, 16); // capacity in pages, tokens per page
    std::array<Token, 32> input{7, 10, 25};
    std::span<const Token> tokens(input);
    constexpr std::uint64_t adapter = 42;
    auto first = index.make_key({}, tokens.first(16), adapter);
    auto a = index.insert(first, 101);
    if (a.status != InsertStatus::Inserted) return 1;
    auto second = index.make_key(a.entry.prefix, tokens.last(16), adapter);
    auto b = index.insert(second, 102);
    if (b.status != InsertStatus::Inserted) return 1;

    std::array<PhysicalPageId, 2> out{};
    auto n = index.match_longest_prefix(tokens, out, adapter);
    index.release(second);
    index.release(first);
    return n == 2 && out[0] == 101 && out[1] == 102 ? 0 : 1;
}
```

- Standalone hashing uses `BlockHasher{}.hash(parent_hash, tokens, salt)`.
  Start with `{}` and feed each digest into the next call. A partial page
  throws `std::invalid_argument`. Scalar and AVX2 use identical unsigned
  arithmetic, with the earlier token in each pair occupying the low 32 bits.
  Serialize `lo` then `hi` in little-endian order for interchange.
- `Backend::Auto` selects AVX2 at runtime on supported x86 systems. The
  AVX2 translation unit alone uses `-mavx2` or `/arch:AVX2`. Unsupported
  targets fall back to `Backend::Scalar`. Use `-DPAGED_KV_ENABLE_AVX2=OFF`
  for a scalar-only build.
- Keys borrow their token spans. Use `make_key` with the preceding entry's
  index-local prefix and the same salt throughout a chain. Each new entry gets
  a unique ID. Even colliding parent hashes with identical children stay
  distinct. Keep parents resident while matching descendants. Removing a
  parent leaves its children releasable by their original keys.
- A new entry starts with one reference. An exact duplicate returns
  `Retained` and increments the original page's count, even at capacity.
  `Full`, `InvalidKey` and `Overflow` leave the index unchanged. The last
  `release` removes the entry. Lookup and prefix matching are read-only.
  Matching stops at the first miss, partial page or end of the output span.
- Construction reserves all storage. On the tested 64-bit build each slot
  costs 56 bytes plus four bytes per token. To avoid the token copy, pass
  `TokenVerifier{matches, context}` as the third constructor argument.
  The callback must compare the entire immutable page for the supplied
  physical ID. Verification also checks the salt and parent ID in both modes.
  Callers manage physical storage and synchronize concurrent writes.

## Measurements

AMD Ryzen 7 5800X, Linux x86-64, GCC 13.3, `-O3`, single thread. Medians of
five trials. Hash timings include chaining. Index timings use precomputed
hashes and 16-token pages with internal token copies. Lookups use shuffled
keys. Fresh inserts replace batches of 256 pages just below each target
load, with deletions outside the timed interval.

| Tokens/page | Scalar ns/page | Scalar M tokens/s | AVX2 ns/page | AVX2 M tokens/s |
|---:|---:|---:|---:|---:|
| 16 | 16.04 | 997.4 | 8.01 | 1997.6 |
| 32 | 21.95 | 1458.1 | 7.90 | 4048.9 |
| 64 | 36.95 | 1731.9 | 12.90 | 4960.9 |

| Cached pages | Load | Hit ns/op | Miss ns/op | Insert ns/op |
|---:|---:|---:|---:|---:|
| 65,536 | 50% | 42.54 | 32.77 | 35.55 |
| 65,536 | 70% | 44.51 | 33.20 | 43.29 |
| 65,536 | 85% | 54.44 | 45.52 | 77.20 |
| 131,072 | 50% | 87.33 | 50.25 | 39.15 |
| 131,072 | 70% | 95.02 | 57.51 | 45.76 |
| 131,072 | 85% | 97.27 | 87.72 | 79.57 |
| 262,144 | 50% | 120.50 | 63.79 | 46.61 |
| 262,144 | 70% | 123.93 | 64.46 | 50.54 |
| 262,144 | 85% | 134.60 | 98.55 | 85.20 |

## Sanitizers

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CXX_FLAGS="-O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

[MIT license](LICENSE)
