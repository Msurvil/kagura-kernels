# hybrid-pe-round-spin-pool

A standalone MIT-licensed C++20 pool for decode rounds with short GPU or I/O gaps. Workers spin between layers of a round and park on a C++20 atomic between requests. The library needs only the standard library and OS threading support.

## Usage

Link the CMake target `round_pool` and include `<hybrid/round_pool.hpp>`.

```cpp
#include <hybrid/round_pool.hpp>
#include <array>

int main() {
    hybrid::PoolOptions opts;
    opts.workers = {{hybrid::CoreKind::performance}, {hybrid::CoreKind::efficiency}};
    opts.p_weight = 2;
    opts.e_weight = 1;
    hybrid::RoundPool pool(2, opts);  // Two workers plus a caller weighted as a P-core.
    std::array<float, 4096> values{};
    {
        hybrid::ScopedRoundGuard round(pool);
        for (int layer = 0; layer < 40; ++layer) {
            pool.parallel_for(0, values.size(), 64, [&](std::size_t lo, std::size_t hi) {
                for (auto i = lo; i < hi; ++i) values[i] += 1.0f;
            });
            // Wait for the next layer's GPU or I/O dependency here.
        }
    }
    return values.back() == 40.0f ? 0 : 1;
}
```

- Use one coordinator. Keep the pool alive across requests. The outermost `begin_round()` wakes and synchronizes all workers. The matching `end_round()` waits for them to enter the park path. A guard pairs these calls, including during exception unwinding. Standalone dispatches park workers after each job.
- `dispatch_sync(n, fn)` invokes `fn(index)` or `fn(index, participant_id)` over `[0, n)`. The caller has ID `worker_count()`. Zero workers gives serial execution. `parallel_for(begin, end, grain, fn)` accepts a half-open tile callback or a single-index callback. Grain must be positive.
- Callbacks share one callable and may run concurrently. Synchronize shared writes and avoid re-entering the same pool. If a callback throws, its participant stops, all participants join, and the coordinator rethrows one exception. Some work may be skipped.
- The successful dispatch path uses a stack-backed callback, a release/acquire generation barrier, cache-line-separated acknowledgements and a lock-free atomic tail index. It takes no pool mutex and makes no heap allocations.

## Topology and idle policy

Supply one `WorkerConfig{core, cpu}` per worker or leave `workers` empty for equal, unpinned P-workers. Set `caller_core` separately. For 8P + 8E, a caller on a P-core leaves 7 P-workers and 8 E-workers. Use the machine's actual logical CPU IDs. Core labels control weighting only. Pinning is best effort on Linux and within the current Windows processor group. Check `worker_pinned(id)` and optionally call `hybrid::pin_current_thread(cpu)` for the caller.

The initial contiguous slices follow the cumulative P/E weights. Up to one eighth of the tasks or tiles form a shared tail, claimed in shrinking batches. Small jobs keep all work in the initial split. Tune weights using representative kernels.

The default x86 loop uses PAUSE. Set `enable_waitpkg = true` for CPUID-gated TPAUSE backoff and check `using_waitpkg()`. After `watchdog` of inactivity (default 50 ms), each worker parks even if the round was left open. The next nonempty dispatch wakes it again. Set the timeout above typical layer gaps. This idle timer does not cancel running callbacks.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest -j1 --test-dir build-release --output-on-failure
./build-release/bench_round_pool 3 --pin
./build-release/bench_round_pool 3

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DROUND_POOL_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest -j1 --test-dir build-sanitize --output-on-failure
```

For MSVC multi-config builds add `--config Release` to the build and `-C Release` to CTest. The combined ASan and UBSan option requires GCC or Clang with GNU flags.

## Measured dispatch + join latency

Linux KVM, four virtual CPUs reporting Ryzen 7 5800X, GCC 13.3 `-O3`, PAUSE, three workers plus the caller. Each row covers 50 rounds × 40 layers after two warmups. Each layer increments one separate counter per participant. Nearest-rank timings exclude the requested 1.0 ms sleeps and round boundaries. The two CV baselines use the same padded spin join.

| Placement | Worker policy | p50 (µs) | p95 (µs) | p99 (µs) |
|---|---|---:|---:|---:|
| Pinned | Park every layer (CV) | 20.990 | 32.420 | 990.447 |
| Pinned | Spin 200 µs then CV | 18.540 | 661.638 | 2326.874 |
| Pinned | Round-scoped | 0.300 | 0.480 | 0.560 |
| Unpinned | Park every layer (CV) | 21.280 | 34.240 | 53.780 |
| Unpinned | Spin 200 µs then CV | 218.349 | 435.059 | 2397.994 |
| Unpinned | Round-scoped | 1938.994 | 4945.857 | 6000.474 |

Median combined round entry and exit cost was 20.820 µs pinned and 2243.774 µs unpinned. `--pin` assigns workers to CPUs 0 through N−1 and the caller to CPU N for all three pools.

**Scheduling matters.** Spinning consumes runnable CPU time and every dispatch waits for the slowest participant. Results varied sharply on this shared VM. An earlier unpinned run reached 0.280 µs p50 and a separate two-worker pinned run reached 2307.034 µs p50. Reserve cores when possible and measure on the target CPU. This host lacked hybrid cores and WAITPKG.
