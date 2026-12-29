# hybrid-pe-steal-scheduler-v2

A C++20 thread pool for Windows and Linux. MIT licensed, with no third-party dependencies.
Link the CMake target `hybrid_steal` and include `<hybrid/thread_pool.hpp>`.

```cpp
#include <hybrid/thread_pool.hpp>
#include <vector>

int main() {
    // On a machine with at least two available cores, set aside one for the OS.
    hybrid::ThreadPool pool(hybrid::TopologyConfig::detect(1));
    std::vector<float> data(8192, 1.0f);

    pool.begin_round();
    for (int layer = 0; layer < 40; ++layer) {
        pool.parallel_for_weighted(data.size(), [&](std::size_t i) {
            data[i] *= 1.01f;
        }, 32);
    }
    pool.end_round();
}
```

## Placement and scheduling

- Live detection selects one available logical CPU per physical core. Windows uses
  `GetLogicalProcessorInformationEx`, `EfficiencyClass` and processor group affinity.
  Linux respects `sched_getaffinity`, groups SMT siblings and tries sysfs `cpu_capacity`
  then `cpuinfo_max_freq`. The largest gap separates the two tiers.
- Reservation removes the last E-cores in group/CPU order before thread creation.
  Uniform live systems reserve trailing physical cores. The default reservation is zero.
  Impossible reservations and pin failures throw. Reservation excludes this pool's
  workers from those cores. It does not change system policy or constrain other threads.
- Each pinned worker measures a dependent integer loop at startup. The best of five
  rates determines its share. This is a workload proxy. Inspect rates using
  `pool.topology().workers()`. For deterministic tests use
  `TopologyConfig::synthetic(8, 12, 4, 1.8, 1.0)`. Simulated CPU IDs are unpinned.
- Initial ranges use rounded cumulative throughput shares. A worker first claims
  chunks from its own range, then visits other ranges. Owner and thieves decrement
  the same lock-free atomic tail with compare-and-exchange. Ranges only shrink.
  The positive grain bounds each claim. Smaller grains allow finer balancing.
  `stats(id)` exposes initial ranges, executed and stolen counts and idle counters.
- Calls are synchronous. Concurrent submitters share one open round and serialize
  dispatches. Callbacks accept `(index)` or `(index, worker_id)`, run concurrently
  in unspecified order and must avoid re-entering the pool. Normal dispatch borrows
  the callable and reuses preallocated 64-byte-aligned slots. Callback exceptions
  can leave work unfinished and are rethrown after all workers finish the dispatch.
- Workers spin for up to 100 µs by default after opening a round and after each layer.
  x86 uses CPUID-gated WAITPKG `_tpause` or `_mm_pause`. Other architectures yield.
  Expired workers park with `std::atomic::wait`. `end_round()` interrupts spinning and
  waits for every worker to acknowledge parking. Set `IdleOptions::spin` to zero
  to park immediately between layers.

## Build and verify

Use CMake 3.20+ and a compiler with C++20 atomic wait support.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHYBRID_STRICT=ON
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_hybrid_steal_v2
```

With Visual Studio use `build\Release\bench_hybrid_steal_v2.exe`.
For combined AddressSanitizer and UndefinedBehaviorSanitizer checks on Linux use GCC or Clang.

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DHYBRID_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

The benchmark alternates equal static and weighted stealing runs over 400 paired
layers after warmup. Two simulated E workers spend 1.8 times as many loop iterations
per item as two P workers. Every eleventh layer makes the final eighth of items
nine times more expensive. Tail jitter is p99 minus p50 in microseconds. The reported
reduction is relative to static jitter and can vary with host load.
