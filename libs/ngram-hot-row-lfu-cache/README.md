# ngram-hot-row-lfu-cache

A fixed-budget C++20 host cache for external N-gram embedding rows. It returns
pinned, read-only pointers and the first batch position of each distinct miss.
The caller owns storage I/O and can submit one read per missing ID. The library
uses the standard library and platform threads. MIT licensed.

## Use

Link the CMake target `ngram::hot_row_cache` and include
`<ngram/hot_row_cache.hpp>`. This example uses a zero-filled buffer in place
of the storage response.

```cpp
#include <ngram/hot_row_cache.hpp>
#include <array>

int main() {
    using namespace ngram;
    HotRowCache cache({std::size_t{2} << 30, 4096, 32, Policy::w_tinylfu});
    std::array<RowId, 3> ids{42, 17, 42};
    std::array<RowView, 3> hits;
    std::array<std::size_t, 3> misses{};
    std::array<std::array<std::byte, 4096>, 3> fetched{};
    std::array<RowInput, 3> fills{};

    auto n = cache.lookup_batch(ids, hits, misses);
    for (std::size_t i = 0; i < n; ++i) {
        auto id = ids[misses[i]];  // 42, then 17
        // Read row id into fetched[i] and wait for completion before insertion.
        fills[i] = {id, fetched[i]};
    }
    // Consume hits[i].data() while hits[i] is live, then drop the pins.
    for (auto& hit : hits) hit.reset();
    if (cache.insert_batch(std::span(fills).first(n)) != n) return 1;
    auto view = cache.lookup(42);
    return view ? 0 : 1;
}
```

- Both lookup outputs need space for every input. Use separate buffers. The
  first `n` miss indices are in input order. A hit has exactly `row_bytes()`
  readable bytes. A miss has a null pointer. All 64-bit IDs are valid.
- A move-only `RowView` pins its slot until reset, replacement or destruction.
  Keep the cache alive through every view and operation. Reusing a lookup
  output replaces its views. A concurrent writer cannot change pinned bytes.
- `insert` copies one complete row. A write to a pinned target or a replacement
  needing a pinned victim returns `InsertResult::busy`. Retry after release or
  skip caching that fill. `insert_batch` validates every width before writing,
  applies rows in order and returns the number inserted or updated. Pass a
  second span for individual results. Updates leave frequency unchanged.
- Lookups take one shard lock at a time, retaining input order within a shard.
  Busy shards are deferred once before waiting. Each batch observes one state
  per shard. Inserts can interleave between shards or individual writes.

## Budget and eviction

`budget_bytes` bounds the cache object plus one 64-byte-aligned allocation.
It includes locks, slot metadata, tables, policy state, padding and one
contiguous payload slab with row strides rounded up to 64 bytes. It excludes
allocator bookkeeping, thread stacks and caller buffers. Valid operations
allocate nothing after construction. Lookup uses the output arrays for
deduplication and bounded stack storage for shard scheduling.

Use 1–256 power-of-two shards. Construction finds the largest equal capacity
per shard that fits, up to 2³⁰ rows per shard. Check `capacity()` and
`memory_bytes()`, or plan with `HotRowCache::required_bytes(config, rows_per_shard)`.
Invalid shapes, insufficient budgets and short buffers throw
`std::invalid_argument`. Unrepresentable sizes throw `std::length_error`.

Each shard uses a power-of-two linear-probing index at most half full.
Backward-shift deletion keeps misses independent of past churn. Lookup and
replacement take expected O(1) per row for fixed widths. Colliding keys can
lengthen probes. Policy operations have bounded cost independent of capacity.
A batch takes expected O(rows + shards).

- **LFU** uses 64 frequency lists and a bitmap of occupied buckets. New rows
  start at one. Hits saturate at 63. Eviction takes the least recent row in
  the lowest bucket. Aging splices list pairs, keeping the higher old count
  ahead of the lower one and preserving order inside each list.
- **W-TinyLFU** uses a 1% LRU window (at least one row) and a segmented main
  queue with up to 80% protected. The window victim must beat the oldest
  probationary row's estimated frequency to displace it. Four independently
  hashed rows of packed 4-bit counters record every lookup, including misses.
  Each sketch row has a power-of-two width at least the shard capacity and 64.

Both policies halve counts after each shard's `aging_interval` lookups
(default 10 × shard capacity). LFU computes a slot's current bucket from its
epoch. Sketch words age lazily on access. Neither policy scans all residents.

## Build and verify

Use CMake 3.20 or newer with a C++20 compiler. The commands below use this
workspace's build-slot wrapper. Outside the workspace, omit `oss-build-slot`.
For multi-configuration generators add `--config Release` to the build and
`-C Release` to CTest. The combined sanitizer option requires GCC or Clang.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/hot_row_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNGRAM_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The eight tests cover mock storage fills, byte-level concurrency, exact
budget boundaries, allocation counts, wraparound probe clusters, both
eviction policies and parity with eager reference models.

## Zipf benchmark

Measured on Linux x86-64, GCC 13 Release, four available CPUs. The trace uses
seed 20261229, 131,072 IDs, 4 KiB rows and batches of 256. Both policies fit
8,064 rows in 32 MiB across 32 shards. Online hit rate counts individual
requests over 524,288 lookups with miss fills after 262,144 warmup requests.

Timing uses 1,048,576 held-out requests against the resulting resident set,
without fills. It includes policy bookkeeping, reading one byte per hit and
releasing views. The benchmark reports the median throughput run of three,
including p50 and p99 batch latency in microseconds. Saved GB/s estimates
four-thread avoided read demand from distinct hits per batch × 4,096 bytes
divided by elapsed seconds. It accounts for duplicate coalescing and does
not measure an NVMe device.

| Policy | α | Online hit | Timed hit | 1T Mrows/s | 4T Mrows/s | 4T p50 / p99 µs | Saved GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| LFU | 0.8 | 47.53% | 48.03% | 31.93 | 61.89 | 10.61 / 55.16 | 105.72 |
| W-TinyLFU | 0.8 | 49.29% | 49.81% | 19.95 | 37.66 | 15.65 / 28.36 | 67.06 |
| LFU | 0.9 | 60.72% | 61.02% | 27.80 | 62.93 | 10.23 / 23.67 | 120.60 |
| W-TinyLFU | 0.9 | 62.28% | 62.86% | 23.53 | 40.04 | 14.57 / 42.61 | 79.76 |
| LFU | 1.0 | 73.35% | 73.32% | 37.96 | 59.04 | 10.33 / 23.88 | 114.58 |
| W-TinyLFU | 1.0 | 74.59% | 75.08% | 27.82 | 46.75 | 13.26 / 46.21 | 94.07 |
| LFU | 1.1 | 83.75% | 83.93% | 42.06 | 57.29 | 9.01 / 32.90 | 103.92 |
| W-TinyLFU | 1.1 | 84.71% | 85.10% | 26.66 | 49.25 | 12.33 / 54.70 | 91.70 |
| LFU | 1.2 | 91.09% | 91.19% | 42.84 | 63.98 | 9.36 / 26.34 | 100.71 |
| W-TinyLFU | 1.2 | 91.60% | 91.85% | 35.99 | 44.96 | 11.44 / 61.41 | 71.98 |
| LFU | 1.3 | 95.49% | 95.51% | 53.48 | 67.61 | 9.68 / 132.85 | 88.23 |
| W-TinyLFU | 1.3 | 95.70% | 95.88% | 41.24 | 56.95 | 10.83 / 134.84 | 75.17 |

In this run W-TinyLFU had the higher online hit rate at every α. LFU
processed more rows per second. Both policies showed higher four-thread
tail latency at α = 1.3.

A separate 2 GiB sizing check with 32 shards on the same host gave these
capacities, including metadata. Each configuration also passed a 4,096-row
write and byte comparison.

| Row size | LFU rows | W-TinyLFU rows |
|---|---:|---:|
| 2 KiB | 1,024,448 | 1,022,432 |
| 4 KiB | 518,176 | 517,664 |
| 8 KiB | 260,608 | 260,480 |
