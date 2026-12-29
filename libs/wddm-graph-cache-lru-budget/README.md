# wddm-graph-cache-lru-budget

A C++20 LRU cache for CUDA Graph executables with a fixed entry capacity and a
runtime VRAM budget. It keys each handle by `(batch_m, seq_bucket, active_mask,
adapter_epoch)`. The library uses only the standard library and requires no CUDA
or Windows headers. [MIT license](LICENSE).

## Usage

Link `wddm::graph_cache` after adding this directory with CMake's
`add_subdirectory`. This complete example uses a host object as the executable.

```cpp
#include <wddm/graph_cache.hpp>
#include <new>

struct Exec {};

int main() {
    constexpr auto MiB = 1ULL << 20;
    wddm::GraphCache cache(128, 512 * MiB, [](void*, void* handle) noexcept {
        delete static_cast<Exec*>(handle);
    });
    const wddm::GraphKey decode{1, 512, 0xff, 7};
    auto* exec = cache.get_or_create(decode, 8 * MiB, []() noexcept {
        return new (std::nothrow) Exec;
    }, true); // Pin on creation.
    if (!exec || cache.lookup(decode) != exec) {
        return 1;
    }
    const auto stats = cache.stats();
    return stats.live_instantiations == 1 && stats.hit_rate() == 0.5 ? 0 : 1;
}
```

With CUDA, return a unique `cudaGraphExec_t` from the factory and call
`cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(handle))` in the destroy
callback. Use a cache per device/context. Keep the context alive through cache
destruction, serialize access and ensure pending GPU work permits release.
Callbacks must be `noexcept` and must not mutate the cache. The optional fourth
constructor argument is passed to the destroy callback as its first argument.

## Budget and lifetime

- The strict ceiling covers the **sum of resident estimates**. Supply conservative
  byte counts. Actual driver allocations, WDDM residency and external handles are
  outside the cache's control. Zero-byte estimates still consume a slot. Capacity
  zero disables admission.
- `get_or_create` evicts before calling the factory on a miss. If the request
  cannot fit alongside pinned entries, it returns null without eviction or creation.
  A null factory result leaves prior evictions in effect. Hits preserve size and pin.
- `insert` takes ownership of an existing unique handle only on
  `InsertResult::inserted`. Null handles, duplicate keys and infeasible admissions
  leave the cache unchanged. Every owned handle gets one synchronous destroy call
  upon removal. Returned handles are borrowed until removal.
- `set_pinned` protects an entry from automatic eviction. Unpinning makes it most
  recently used. `set_budget` evicts in LRU order or rejects the change intact if
  pins exceed the new limit. Explicit `erase`, `clear` and destruction release pins too.
- `lookup` and `get_or_create` count hits and misses. `peek` inspects handle, bytes
  and pin without affecting recency or stats. `stats()` reports current counts and
  bytes, cumulative automatic evictions, and hit rate as a fraction (zero before
  the first request). `clear` preserves cumulative counters.

Construction allocates the node pool and a flat linear-probing index. Lookups
are expected O(1). Only unpinned entries belong to the intrusive doubly linked
LRU list. Each eviction takes O(1) plus callback time, using a back-reference to
mark the index slot deleted. Admission occasionally rebuilds the index in place
when live and deleted slots reach 75%. Cache operations allocate no memory after
construction, excluding user callbacks.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. `oss-build-slot` is the host's build
semaphore. Omit that prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/graph_cache_bench --check

CXX=clang++-18 oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DWDDM_SANITIZE=ON
oss-build-slot cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

All 16 CTests passed in GCC Release and Clang 18 Debug with ASan, leak detection
and UBSan. A deterministic 100,000-operation comparison with a linear reference
model checks membership, eviction order, counters and byte totals
after each operation. The run created and destroyed 34,417 heap objects with
zero left live. A separate C++ allocation audit recorded zero allocations across
300,000 requests and 10,000 churn inserts after construction.

## Lookup benchmark

Linux x86-64, AMD Ryzen 7 5800X (KVM), GCC 13.3 Release (`-O3`), one CPU.
The cache held 1,024 handles including 64 pinned. Each median uses nine runs of
1,048,576 lookups after warmup, replaying a seeded 32,768-key trace. Timing includes
a result checksum and excludes trace generation. `--check` requires each workload's
median to stay below 40 ns on the machine running the benchmark.

| Workload | Hit rate | Median ns/lookup |
| --- | ---: | ---: |
| Pinned hits | 100% | 3.67 |
| Unpinned hits with LRU updates | 100% | 10.56 |
| Mixed | 89.8% | 15.37 |
| Misses | 0% | 11.86 |
