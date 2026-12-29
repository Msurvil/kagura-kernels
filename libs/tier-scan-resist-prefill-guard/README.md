# tier-scan-resist-prefill-guard

`tier-scan-resist-prefill-guard` is a standalone C++20 cache-policy library for decode workloads that are interrupted by sequential prefill scans. It has no runtime dependencies and uses fixed slot, bucket, sketch, and ghost arrays allocated during construction. Access, lookup, list movement, and eviction perform no heap allocation.

## Policies

- `LruCache` is a byte-capacity intrusive LRU.
- `WTinyLfuCache` combines a window LRU, a four-row 4-bit Count-Min Sketch, and probationary/protected SLRU lists.
- `S3FifoCache` uses a small FIFO, a main FIFO with reference counters, and a fixed ghost queue.
- `PhaseAwareGuard` wraps any policy. After a configurable Prefill burst threshold, cold Prefill misses are bypassed while resident keys and Decode accesses continue through the wrapped policy.

All policies implement `TierCachePolicy`, which exposes `access`, `contains`, `clear`, byte usage, entry count, statistics, and a stable policy name. Entry sizes are counted in bytes, and oversized or zero-sized requests are rejected.

## Trace and oracle support

`generate_trace` creates deterministic interleaved traces with Zipfian Decode keys and sequential Prefill bursts. `BeladyOracle::evaluate` computes the exact offline optimum for finite traces. Uniform-size traces use the farthest-next-use algorithm. Variable-size traces use an exhaustive state solver that considers every feasible post-miss cache state.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
./build-rel/tier_cache_bench
```

The sanitizer configuration is built separately.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Measured benchmark

The Release benchmark uses 50,000 Decode operations, a 96-key Zipfian hot set, 512-key Prefill bursts every 768 Decode operations, 256 bytes of capacity, and one byte per entry. One run produced the following values. Throughput is machine-dependent.

| policy | total hit rate | Decode hit rate | protected Decode retention | operations/sec |
| --- | ---: | ---: | ---: | ---: |
| LRU | 0.5347 | 0.8905 | 0.4375 | 88,417,780 |
| W-TinyLFU | 0.5742 | 0.9563 | 0.9688 | 40,810,466 |
| S3-FIFO | 0.5544 | 0.9233 | 1.0000 | 106,449,745 |
| Guard+W-TinyLFU | 0.5850 | 0.9744 | 1.0000 | 75,938,840 |
| Guard+S3-FIFO | 0.5544 | 0.9233 | 1.0000 | 162,045,414 |

The benchmark reports the guarded policies with their wrapped policy names, so the effect of the prefill bypass is visible in the table.

## Layout and license

Public headers are under `include/tier_cache`, implementation is under `src`, focused CTests are under `tests`, and the reproducible benchmark is under `bench`. The project is released under the repository's existing MIT license.
