# kv-radix-prefix-cache-v2

A standalone MIT-licensed C++20 prefix cache for caller-managed KV pages.
It uses only the standard library and platform threads. Link the CMake target
`kv_radix::prefix_cache` and include `<kv_radix/prefix_cache.hpp>`.

## Example

```cpp
#include <array>
#include <kv_radix/prefix_cache.hpp>

void return_to_pool(kv_radix::Release event) noexcept;  // Supplied by the application.

void example() {
    using namespace kv_radix;
    Config config{128, 2, 16};  // Page capacity, tokens per page, stripes.
    config.tenants[7] = TenantPolicy{8, 32, 2};  // Floor, ceiling, priority weight.
    PrefixCache cache(config, return_to_pool);
    const NamespaceId ns{7, 3};
    const std::array<Token, 4> tokens{12, 24, 36, 48};
    const std::array<PageId, 2> ids{101, 102};
    if (cache.insert(ns, tokens, ids, {.expires_at = 50}) != InsertResult::inserted)
        return;  // This fresh cache accepted no IDs on failure.
    auto lease = cache.lookup(ns, tokens);
    cache.expire_before(50);  // Future lookups miss. The lease still pins both IDs.
    lease.reset();           // Returns 102, then 101, to the pool.
}
```

## Contract

- Each radix edge holds one complete token block. Lookup returns the longest
  complete prefix in exactly one `{tenant_id, adapter_id}` namespace. Give each
  model or adapter combination a distinct adapter ID within its tenant.
- Insert a nonempty, page-aligned path with one globally unique physical ID per
  block. Repeat the existing prefix IDs exactly. Only `inserted` transfers the
  new suffix. A refresh extends deadlines and updates recency. Rejections
  leave ownership and the existing tree unchanged.
- The caller advances logical time with `expire_before(t)`. Deadlines at or
  below the monotonic watermark expire. Omitted deadlines are unlimited.
  Reused ancestors inherit the latest deadline of all paths through them.
  Expiry overrides floors. Detached pins still count toward both budgets.
- Tenant limits span adapters. Floors protect resident pages under pressure
  without setting aside idle capacity. At the ceiling, admission first finds
  victims in that tenant. Global pressure can then select any eligible leaf.
  Pinned pages and required ancestors are protected. Insufficient candidates
  yield `no_space` without partial eviction.
- Victims maximize access age divided by the product of tenant and admission
  weights. Ties prefer older access, then lower page ID. Higher weights protect
  pages longer. LRU uses access order independently of the TTL clock.
- Callbacks run outside locks in victim order, ascending ID for immediate
  expiration and shutdown, and leaf to root for deferred lease releases.
  Concurrent calls may interleave. The callback must be thread-safe, must
  never throw, and must outlive outstanding leases. Reuse IDs only after
  release. Finish cache operations before destruction. Leases may outlive it.
- Lookups take one shared stripe lock. Refreshes take one exclusive stripe
  lock. Structural writes coordinate the global registry and lock the target
  and candidate stripes. Ceiling pressure scans that tenant, global pressure
  scans the registry. TTL sweeps and `verify_invariants()` lock all stripes.

## Build and test

Use CMake 3.20+ with a C++20 compiler. For MSVC multi-configuration builds,
add `--config Release` to the build and `-C Release` to CTest. The combined
sanitizer option requires GCC or Clang.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_mt_prefix_cache

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKV_RADIX_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measurements

GCC 13.3, Linux, `-O3`. Each row shows median wall time over five trials of
400,000 operations with 64 tenants, 32 stripes and 256 pages. Lookups hit
two-page paths. The mixed workload replaces a page on every insert. The
reported ns/op is elapsed time divided by aggregate operations.

| Threads | Lookup M ops/s | ns/op | 90% lookup, 10% insert M ops/s | ns/op |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.404 | 80.6 | 7.914 | 126.4 |
| 2 | 12.030 | 83.1 | 4.212 | 237.4 |
| 4 | 12.454 | 80.3 | 5.298 | 188.7 |

Both GCC release and Clang 18 ASan + UBSan passed 9/9 tests. The four-thread
stress test performs 100,000 operations, runs 401 invariant audits and accounts
for every accepted page through destruction.
