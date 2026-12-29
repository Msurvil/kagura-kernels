# adaptive-radix-trie

A header-only C++20 Adaptive Radix Tree for ordered byte keys and token prefixes.
MIT licensed, with no dependencies beyond the C++ standard library.

```cpp
#include <adaptive_radix_trie/art_map.hpp>
#include <iostream>

int main() {
    art::ArtMap<int> cache;
    cache.insert("model.", 1);
    cache.insert("model.layers.", 2);
    std::size_t bytes = 0;
    if (auto* v = cache.longest_prefix_match("model.layers.7", &bytes))
        std::cout << *v << " matched " << bytes << " bytes\n"; // 2, 13 bytes

    cache.for_each_with_prefix("mod", [](std::string_view key, const int& v) {
        std::cout << key << " = " << v << '\n';
    });
}
```

Add `include/` to your include path, or use `add_subdirectory(adaptive-radix-trie)`
and link `art::adaptive-radix-trie`. An installed CMake package also supports
`find_package(adaptive-radix-trie CONFIG REQUIRED)`.

## Semantics

- Keys are copied from `std::string_view`. Empty keys and every byte value are
  valid. Pass an explicit length for embedded zeroes. For numeric token IDs,
  use the same fixed-width big-endian encoding for keys and queries.
- `insert(key, value)` returns true for a new key and false for replacement.
  `erase(key)` returns whether the key existed. `size()` and `empty()` are constant time.
- `find(key)` and `longest_prefix_match(query, &bytes)` return a value pointer or
  null. The optional length is zero on a miss or an empty-key match. Pointers
  remain valid until that key is replaced or erased, or the tree is destroyed.
  Trees are movable and a moved-from tree is empty.
- `for_each_with_prefix(prefix, fn)` visits matching full keys in unsigned byte
  order, shorter keys first when one is a prefix of another. The callback
  receives a key view valid only during that call and a const value reference.
  Avoid modifying the tree during a scan. An empty prefix visits every key.
- `verify_invariants()` audits node capacities, compressed shape, child indexes,
  ordering, ownership and value count. `memory_bytes()` sums the tree object,
  nodes, inline values and external prefix buffers. Both walk the tree.

A branch has a separate terminal leaf and up to 256 byte edges. Prefixes of up
to 16 bytes fit inline. A mismatch splits the compressed path, and erase merges
redundant branches. Node4 and Node16 store sorted labels, Node48 maps labels
to dense slots, and Node256 uses direct indexing. Nodes grow at 5, 17 and 49
children and shrink at 4, 16 and 48. Node16 compares all labels with one
128-bit SSE2 comparison and a masked movemask, also on AVX2 targets. Other
targets use scalar search. Define `ART_DISABLE_SIMD` consistently across
translation units to force scalar search.

## Build and test

Use CMake 3.21+ and a C++20 compiler such as GCC, Clang or MSVC. The sanitizer
configuration below uses Clang on Linux with leak detection enabled in CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_art 100000

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=clang++ -DART_SANITIZE=ON -DART_BUILD_BENCHMARK=OFF
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

CTest exercises default and scalar search, every resize boundary, binary keys,
long and nested prefixes, value lifetimes, and 50,000 seeded operations checked
against `std::map<std::string, std::uint64_t>`.

## Measurements

Linux x86-64 VM, AMD Ryzen 7 5800X, GCC 13.3, libstdc++, `-O3 -DNDEBUG`.
Medians of three runs per container. Inserts and successful lookups use
independently shuffled keys. Each scan visits 100 matches and sums the values.
Scan time is per query over 128 sampled prefixes. The hash table reserves
capacity during insertion and checks every key for a prefix scan. The ordered
map starts at `lower_bound`. The benchmark checks lookup and scan sums.

| Keys | Workload | Container | Insert ns/op | Lookup ns/op | Scan ns/op | Bytes/key |
|---:|---|---|---:|---:|---:|---:|
| 100k | Tensor | ArtMap | 224.2 | 136.5 | 1,992.1 | 56.2 |
| 100k | Tensor | std::unordered_map | 156.8 | 97.9 | 786,375.5 | 124.9 |
| 100k | Tensor | std::map | 410.1 | 386.0 | 2,785.2 | 132.3 |
| 100k | Prompt | ArtMap | 288.5 | 191.1 | 2,772.0 | 94.0 |
| 100k | Prompt | std::unordered_map | 197.8 | 148.6 | 984,995.7 | 161.6 |
| 100k | Prompt | std::map | 534.8 | 457.6 | 3,556.0 | 169.0 |
| 500k | Tensor | ArtMap | 428.9 | 288.8 | 6,760.1 | 56.2 |
| 500k | Tensor | std::unordered_map | 298.8 | 239.8 | 14,486,848.7 | 124.6 |
| 500k | Tensor | std::map | 876.9 | 862.0 | 9,448.5 | 132.3 |
| 500k | Prompt | ArtMap | 678.3 | 481.0 | 9,778.7 | 94.0 |
| 500k | Prompt | std::unordered_map | 307.1 | 303.7 | 23,357,456.9 | 161.3 |
| 500k | Prompt | std::map | 1,038.3 | 915.1 | 9,499.4 | 169.0 |

Bytes/key covers retained container storage. The standard containers use a
counting allocator for nodes and buckets plus each long key's capacity and
terminator. All figures exclude allocator overhead, input data, temporary
storage and allocations owned by values. The synthetic tensor names share
layer and expert stems. Prompts contain chains of five nested prefixes.
Results depend on prefix sharing, hardware and allocator behavior.
