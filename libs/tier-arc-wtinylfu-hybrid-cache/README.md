# tier-arc-wtinylfu-hybrid-cache

A standalone C++20 eviction policy for a byte-capped tier of mixed-precision MoE experts.
The library uses only the standard library and is [MIT licensed](LICENSE). It manages
keys, sizes and stable slot IDs. The caller stores and transfers the expert blobs.

## Build and test

Use CMake 3.20+ and a C++20 compiler. Release uses `-O3` with GCC and Clang.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_hybrid_cache

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DTIER_CACHE_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

The sanitizer option enables ASan and UBSan on GCC or Clang. With a Visual Studio
generator, the Release benchmark is in `build-release/Release/`.

## Use

Link the CMake target `tier_cache`. Both `HybridCache` and `LruCache` expose the
[same interface](include/tier_cache/cache.hpp). Use one owner or synchronize externally.

```cpp
#include <tier_cache/cache.hpp>

tier_cache::HybridCache cache(256ULL << 20, 36);  // 256 MiB, at most 36 residents
auto core = cache.pin({0, 3}, 10'066'330);       // 9.6 MiB rounded to bytes
auto result = cache.access({4, 9}, 7'444'890);  // 7.1 MiB
auto victims = cache.evictions();
```

- Keys are `{layer, expert_id}`. A `hit` reuses the existing slot. On `admitted`,
  retire each victim's payload before installing the new blob at `result.slot`.
  The victim span expires on the next `access` or `pin`. A nonresident result has
  `no_slot` and an empty victim span. A `filtered` miss can be served uncached.
- `pin` bypasses admission and can promote an existing resident in place. Its slot
  stays pinned for the cache lifetime. `lookup` observes residency without a touch.
- The byte budget covers resident payloads, including pins. The independent slot
  limit is 1 through 2²⁸. Zero-sized requests and size changes to a resident key
  return `invalid_size` and `size_mismatch`. An impossible fit returns `no_space`.

## Policy and bounds

A one-entry recency window feeds ARC. A resident reuse promotes to T2. Under
pressure the outgoing window entry competes with ARC victims for admission to T1.
When the window cannot cover the incoming bytes, a new key must show repeat demand
before displacing ARC entries. The B1 and B2 ghost lists share one slot limit
and shift the T1 byte target on returns. Pinned slots are outside victim lists.

A blocked four-row Count-Min Sketch uses saturating 4-bit counters and a Bloom
doorkeeper for first touches. Every ten requests per sketch block on average,
a global epoch advances. Each touched block applies all pending halvings in
constant time and clears its doorkeeper. No reset sweeps the table.

Both policies preallocate intrusive lists, slot storage and an open-addressed
power-of-two index. Probes span at most 32 cells. Collisions beyond that use a
preallocated compressed radix tree of depth at most 64. Each request plans at
most **64 victims** before changing residency. Larger plans return `victim_limit`
without partial eviction. The 9.6/7.1 MiB mix needs at most two victims. All
hot operations have fixed work bounds and allocate nothing. Construction and
the allocating `check_invariants()` diagnostic are linear in the slot limit.

## Benchmark

`bench_hybrid_cache` reports the median of seven timed replays, excluding trace
generation and warm-up. Both policies start with the same 128 experts. Requests
use a seeded Zipf distribution with exponent 1.05. The alternating workload
runs 1,024 unique prefill requests before every 256 decode requests. Rotating
decode cycles through four disjoint sets. Bytes saved equals LRU miss bytes
minus hybrid miss bytes, counting filtered requests as misses.

On a Ryzen 7 5800X with GCC 13.3 Release, one run measured 16.25 ns/op for warm
decode, 18.27 ns/op for alternating phases and 20.38 ns/op for rotating decode.
During alternating phases the hybrid retained **99.79%** decode hits versus
**71.98%** for LRU, saving 318,853,101,810 bytes over 655,360 requests.
The 50 ns target concerns average policy time. Individual calls, hardware and
payload transfer costs vary.
