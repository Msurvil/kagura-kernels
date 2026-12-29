# consistent-hash-ring

A zero-dependency C++20 library for sending requests with the same LLM prefix to
the same worker. MIT licensed. Use stable, unique 32-bit worker IDs across routers.

## Routing

Link the CMake target `consistent_hash_ring::consistent_hash_ring` after
`add_subdirectory(consistent-hash-ring)`, or compile `src/consistent_hash_ring.cpp`
with `include/` on the header search path.

```cpp
#include "consistent_hash_ring.hpp"

int main() {
    using namespace consistent_hash;
    const Node workers[] = {{10, 2}, {20, 1}, {30, 1}};
    const ConsistentHashRing ring(workers);
    const auto key = hash_prefix("shared system prompt");
    const auto primary = ring.route(key);
    const auto replicas = ring.route_top_k(key, 2);

    const std::uint32_t active[] = {12, 3, 5};
    const std::uint32_t limits[] = {12, 8, 0};  // worker 30 is draining
    const auto admitted = ring.route_bounded(key, active, 1.25, limits);

    const NodeId ids[] = {10, 20, 30};
    const MaglevRouter maglev(ids);
    const auto equal_share = maglev.route(key);
    return primary && replicas.size() == 2 && admitted == 20 && equal_share ? 0 : 1;
}
```

- **Ring** places 1,024 virtual nodes per unit of positive integer weight by
  default. A binary search over the sorted 64-bit points finds the clockwise
  successor in O(log V) for V points. `route_top_k` walks clockwise from there
  and returns up to k distinct IDs in fallback order.
- **Bounded loads** follow the clockwise overflow rule of Mirrokni et al.
  Supply active counts and optional hard limits in constructor order. Zero
  limits exclude workers from both sums. For each remaining worker the cap is
  `ceil(cap_factor * (sum(active) + 1) * weight / sum(weights))`. The factor
  must be finite and at least 1. Routing scans the load snapshot, then walks
  the ring until a worker is below both caps. It returns `std::nullopt` if
  none qualifies. Callers must synchronize selection and reservation to
  enforce the cap across concurrent requests.
- **Maglev** assigns equal shares, differing by at most one slot. Choose a prime
  table size at least as large as the pool (default 65,537). Lookup takes one
  modulo and one table read in O(1).

Both routers copy their input and support concurrent reads. Construct a new
snapshot on membership changes. Input order does not affect placement. Empty
pools return `std::nullopt` or an empty vector. Supply a uniform 64-bit hash or
use `hash_prefix` on consistently encoded bytes (FNV-1a followed by SplitMix64).

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_hash_ring
```

With a Visual Studio generator, the benchmark is in `build-release/Release/`.
For a separate Clang or GCC sanitizer build on Linux, run

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measurements

Linux x86-64, AMD Ryzen 7 5800X, GCC 13.3, `-O3 -DNDEBUG`. Single-threaded
medians of seven trials with default settings and equal weights. Each lookup
trial routes one million prehashed keys after warmup. Rebuild times cover
construction of a fresh snapshot.

| Router | Workers | ns/route | M routes/s | Rebuild (ms) |
|---|---:|---:|---:|---:|
| Ring | 8 | 60.57 | 16.51 | 0.275 |
| Maglev | 8 | 1.91 | 523.88 | 0.720 |
| Ring | 32 | 79.11 | 12.64 | 1.670 |
| Maglev | 32 | 2.36 | 424.57 | 1.066 |
| Ring | 128 | 94.88 | 10.54 | 5.083 |
| Maglev | 128 | 1.66 | 602.71 | 0.880 |

Starting from 16 workers, adding one moved 5.821% of 100,000 keys on the ring
and 6.162% on Maglev. Removing one moved 6.239% and 6.523%, respectively.
With 100,000 Zipf-distributed requests (exponent 1.3), a factor of 1.25 reduced
the peak worker load from 30,016 to 7,813. The test checks the cap after every
admission.
