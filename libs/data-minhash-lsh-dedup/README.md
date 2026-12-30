# data-minhash-lsh-dedup

`data-minhash-lsh-dedup` is a standalone C++20 library for streaming exact and near-duplicate detection in code or text collections. It has no runtime dependencies and is released under the repository MIT license.

## Features

- A 64-byte-aligned, cache-blocked Bloom filter using Kirsch-Mitzenmacher double hashing.
- Configurable false-positive rate with a default of `1e-4`.
- Exact verification with independent 64-bit and 128-bit content hashes after a Bloom hit.
- 128-lane MinHash signatures over rolling byte shingles.
- AVX2 updates in groups of eight 32-bit permutations with a scalar implementation for portability.
- 32 bands of four rows by default, followed by Union-Find clustering.
- Synchronous document ingestion that retains hashes, signatures, and compact LSH metadata instead of document bodies.

## Basic use

```cpp
#include "data_minhash_lsh_dedup/deduplicator.hpp"

using namespace data_minhash_lsh_dedup;

DedupConfig config;
config.expected_documents = 1'000'000;
config.jaccard_threshold = 0.85;
Deduplicator pipeline(config);

const std::size_t first = pipeline.add(source_text);
const std::size_t second = pipeline.add(other_text);
pipeline.finish();

if (pipeline.representative(first) == pipeline.representative(second)) {
  // The documents belong to one duplicate cluster.
}
```

`bands * rows_per_band` must equal 128. `add` consumes its `string_view` before returning, and `add_chunk` accepts a span of views for bounded batch processing. The pipeline stores one 128-lane signature, two hashes, and LSH bucket membership per document.

## Build and test

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The sanitizer configuration uses AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Benchmark

The Release benchmark processes 2,000 deterministic 4 KiB documents. The following measurements were recorded from `build-rel/minhash_dedup_bench` in this repository.

| Path | Throughput |
| --- | ---: |
| Scalar MinHash | 68.31 MB/s, 16,677 docs/s |
| AVX2 MinHash | 77.60 MB/s, 18,945 docs/s |
| Bloom lookup | 0.117 Mops/s |

The benchmark prints the values for the current machine on every run. The AVX2 target is enabled by default on GCC and Clang with `-mavx2`. Set `-DDATA_MINHASH_ENABLE_AVX2=OFF` for a portable scalar-only build.
