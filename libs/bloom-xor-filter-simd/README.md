# bloom-xor-filter-simd

Zero-dependency C++20 membership filters for 64-bit KV prefix hashes. A negative
result rules out a cached prefix. Confirm positives against the cache. MIT licensed.

## Use

Add this directory with `add_subdirectory(bloom-xor-filter-simd)` and link
`target_link_libraries(your_target PRIVATE bxf::filters)`.

```cpp
#include <bloom_xor_filter_simd.hpp>
#include <array>

int main() {
    const std::array<std::uint64_t, 3> hashes{42, 101, 700};
    bxf::BlockedBloomFilter live(100'000);
    for (auto hash : hashes) live.insert(hash);

    const bxf::XorFilter8 frozen(hashes);
    const auto bytes = frozen.serialize();
    const auto restored = bxf::XorFilter8::deserialize(bytes);
    return live.contains(42) && restored.contains(42) ? 0 : 1;
}
```

- **BlockedBloomFilter** uses 12 bits per expected key by default, rounded up
  to whole 64-byte lines. Each operation touches one aligned filter line, with
  one bit in each of eight lanes. Inserts and lookups allocate nothing. Exceeding
  capacity increases false positives. Synchronize writers with all readers.
- **Backend selection** defaults to runtime AVX2 detection with scalar fallback.
  The optional second constructor argument selects `BlockedBloomFilter::Backend`
  (`Auto`, `Scalar`, or `AVX2`). Forcing unavailable AVX2 throws
  `std::invalid_argument`. The third argument sets bits per key.
- **XorFilter8 and XorFilter16** deduplicate the input, peel a three-part graph
  and assign fingerprints in reverse order. Construction tries up to 128
  deterministic seeds before throwing `std::runtime_error`. Rebuild to change
  the set. Lookup uses three branchless table reads. Concurrent reads are safe.
- **Xor snapshots** use little-endian versioned headers and a checksum for
  accidental corruption. Invalid headers, mismatched widths, incorrect lengths
  and checksum failures throw `std::invalid_argument`. Snapshot overhead is 32 bytes.

## Build and test

CMake 3.21+ and GCC, Clang or MSVC with C++20 support. AVX2 requires x86 and
can be disabled with `-DBXF_ENABLE_AVX2=OFF`. Only the SIMD code targets AVX2.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1 --config Release
ctest --test-dir build-release -j1 -C Release --output-on-failure
./build-release/bench_filters

# ASan and UBSan on GCC or Clang
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBXF_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measurements

AMD Ryzen 7 5800X, GCC 13.3, Linux, Release `-O3`. Each figure is the median
of seven warm passes over one million absent hashes. Serial queries feed each
result into the next key. Batch queries are independent, and throughput uses
batch time. Bits/key counts the filter payload only.

| Keys | Filter | Bits/key | Serial ns/query | Batch ns/query | M queries/s |
|---:|:---|---:|---:|---:|---:|
| 100k | Bloom scalar | 12.0013 | 9.63 | 6.28 | 159.14 |
| 100k | Bloom AVX2 | 12.0013 | 9.29 | 3.60 | 277.73 |
| 100k | XorFilter8 | 9.8426 | 8.63 | 2.99 | 334.73 |
| 100k | XorFilter16 | 19.6853 | 9.42 | 3.36 | 297.26 |
| 1M | Bloom scalar | 12.0003 | 16.08 | 8.91 | 112.27 |
| 1M | Bloom AVX2 | 12.0003 | 16.13 | 5.32 | 187.94 |
| 1M | XorFilter8 | 9.8403 | 17.18 | 5.15 | 194.17 |
| 1M | XorFilter16 | 19.6805 | 18.61 | 5.47 | 182.97 |

All filters had **zero false negatives on 100,000 keys**. CTest checks false
positives on 500,000 disjoint probes within six standard deviations plus one
hit. The Bloom model averages over the binomial distribution of keys per line.

| Filter | Expected FPR | Observed FPR | False positives |
|:---|---:|---:|---:|
| Bloom (both backends) | 0.42198% | 0.4172% | 2,086 |
| XorFilter8 | 0.390625% | 0.3912% | 1,956 |
| XorFilter16 | 0.001526% | 0.0026% | 13 |
