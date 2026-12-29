# prefill-chunked-kv-allocator

`prefill-chunked-kv-allocator` is a standalone C++20 library for paged KV-cache allocation during chunked prefill. It has no runtime dependencies and keeps allocator metadata in fixed arrays created by the constructor.

## Features

- O(1) free-page stack allocation with a fixed page pool.
- Chained 64-bit content hashes for full token blocks. Matching blocks are shared by reference count.
- Zero-ref full blocks stay in an intrusive LRU prefix cache. Allocation evicts the least recently used cached blocks before reporting exhaustion.
- Incremental reservations support chunks that start or end inside a page. Full blocks are deduplicated while a trailing partial page remains private.
- Commit paths use preallocated sequence, hash-table, planning, and result storage. They do not allocate from the heap.
- `check_invariants()` verifies the page-conservation equation `pinned + cached_evictable + free == total_pages` and validates the free stack and LRU links.

## Minimal usage

```cpp
#include "prefill_chunked_kv_allocator/allocator.hpp"
#include <cstdint>
#include <span>
#include <vector>

using prefill_chunked_kv_allocator::ChunkedKVAllocator;

ChunkedKVAllocator::Config config;
config.page_size = 16;
config.total_pages = 4096;
config.max_sequences = 1024;
config.max_context_tokens = 131072;
ChunkedKVAllocator allocator(config);

std::vector<std::uint64_t> tokens(4096);
auto reservation = allocator.reserve_chunk(42, tokens.size());
if (!reservation) {
    // Handle reservation.error.
}
auto commit = allocator.commit_chunk(42, std::span<const std::uint64_t>(tokens));
if (!commit) {
    // Handle commit.error.
}
// commit.reused_tokens reports matched block tokens.
// commit.newly_allocated_pages is a span valid until the next commit.
allocator.release_sequence(42);
```

A sequence can reserve and commit multiple chunks. The token type may be any integral type through the templated overload. Full blocks use a chained hash seeded with `initial_hash()`. The allocator stores token words for each page so a partial page can be completed by a later chunk without allocating temporary buffers.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The test suite covers allocation, prefix reuse, partial-page transitions, eviction, boundaries, deterministic results, hot-path allocation behavior, and randomized conservation checks. An ASan+UBSan configuration is also supported with the same commands and sanitizer flags supplied through CMake.

## Benchmark

`bench/chunked_kv_bench.cpp` runs 128 requests sharing a 4096-token prompt with 16-token pages. A Release run in this workspace produced:

```
requests=128 pages_allocated=256 reused_tokens=520192 ns_per_page=69.2271 savings_ratio=0.992188
```

The savings ratio compares allocated pages with the 32,768 pages that would be required without prefix sharing. `ns_per_page` uses the total measured loop time divided by the allocated and reused page-equivalents.

## License

MIT. The existing repository license remains unchanged.
