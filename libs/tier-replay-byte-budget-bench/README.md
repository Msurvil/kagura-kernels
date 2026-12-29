# tier-replay-byte-budget-bench

`tier-replay-byte-budget-bench` is a standalone C++20 replay simulator for byte-budgeted caches. It models heterogeneous blocks such as multi-precision expert tensors and compares `LRU`, `SLRU`, `ARC`, `W-TinyLFU`, and offline `Belady-MIN` with one strict byte capacity.

## Design

- Every request carries a key, byte size, and optional weight. An item larger than the configured budget is fetched for the request and is left out of the cache.
- Each policy exposes the same `Policy::access` operation. `replay` checks `used_bytes() <= byte_budget()` after every event and throws if a policy violates the invariant.
- `ARC` tunes its target `p` in bytes. `SLRU` uses byte-sized probationary and protected segments. `W-TinyLFU` keeps a byte-sized admission window and saturating frequency counters.
- `BeladyMIN` receives the complete finite trace. `FarthestNextUse` evicts the resident item with the most distant next request. `ByteNormalized` uses `(next-use distance * request weight) / resident bytes` and evicts the largest score, with never-used-again items ranked last.
- `ReplayMetrics` reports request hit rate, byte hit rate, bytes fetched on misses, eviction count, and transfer latency. A hit uses `fast_gbps`, while a miss uses `slow_gbps`, with decimal gigabytes per second.
- Workload generators are deterministic for a seed and include stationary Zipf, phase-shift drifting hot sets, mixed-size hot/cold traffic, and bursty scan pollution.
- `summary_csv` and `summary_markdown` provide stable machine-readable and report-friendly tables.

The library has no runtime dependencies. Public headers are under `include/tier_replay`, implementations are under `src`, tests are under `tests`, and the reproducible benchmark is `bench/throughput.cpp`.

## Build and test

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

The test suite contains eight focused CTests covering policy behavior and byte invariants, Belady parity, workload generation, metrics and latency, deterministic replay, hit-path allocation checks, boundary cases, and report formatting.

## Benchmark

Run the Release benchmark with

```sh
./build-rel/tier_replay_bench
```

The benchmark uses 20,000 events, 128 keys, a 64,000,000-byte budget, and fixed seed `20261229`. The following averages are from one Release run in this repository. Throughput is in million replay events per second.

| Policy | Avg throughput | Avg request hit rate | Avg byte hit rate |
|---|---:|---:|---:|
| LRU | 33.022 | 0.550 | 0.549 |
| SLRU | 27.913 | 0.585 | 0.584 |
| ARC | 18.428 | 0.602 | 0.604 |
| W-TinyLFU | 28.269 | 0.505 | 0.500 |
| Belady-MIN | 7.905 | 0.720 | 0.729 |
| Belady-MIN-byte-normalized | 6.210 | 0.683 | 0.714 |

The executable also prints one CSV-like line per workload and a Markdown summary containing fetched bytes, evictions, and simulated transfer seconds.

## Minimal use

```cpp
#include "tier_replay/cache.hpp"

using namespace tier_replay;

Trace trace{{7, 2'500'000, 1.0}, {9, 8'000'000, 2.0}, {7, 2'500'000, 1.0}};
LRU policy(10'000'000);
ReplayResult result = replay(policy, trace, TransferRates{20.0, 2.0}, true);
```

The project is distributed under the repository's existing MIT license.
