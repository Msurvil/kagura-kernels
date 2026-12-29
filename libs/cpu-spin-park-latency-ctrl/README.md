# cpu-spin-park-latency-ctrl

A standalone MIT C++20 worker pool for bursts of parallel work separated by
short inter-layer gaps. It uses the standard library and platform intrinsics.

## Use

Link the CMake target `spin_park::spin_park`. This example runs two dependent
layers, then tells the workers to stop spinning.

```cpp
#include <spin_park/controller.hpp>
#include <array>

int main() {
    spin_park::AdaptiveSpinParkController pool(4);
    std::array<double, 1024> values{};
    pool.dispatch_and_wait(values.size(), [&](std::size_t i) { values[i] = i + 1.0; });
    pool.dispatch_and_wait(values.size(), [&](std::size_t i) { values[i] *= 0.5; });
    pool.end_round();
    return values.back() == 512.0 ? 0 : 1;
}
```

- Use one producer. Overlapping nonempty dispatches, `arrival_stats()` and
  `end_round()` throw `std::logic_error`. Destroy the controller after use.
- Worker `w` processes indices `w, w + worker_count(), ...` below the task
  count. Workers share the callable by reference. Protect shared writes.
  Zero tasks do nothing. Successful dispatches require no pool allocations.
- A throwing worker skips the rest of its indices. The producer waits for all
  workers, rethrows one exception and can reuse the pool.

## Timing and synchronization

The first nonempty dispatch starts a round. A steady clock measures consecutive
dispatch starts within a round, including work time. `arrival_stats()` reports
the latest interval, an EWMA with weight 0.25, and the nearest-rank p90 of up
to 32 recent intervals. `SpinPolicy` also accepts timestamps for trace replay.

Each dispatch sets `spin_budget_us = ceil(clamp(k * p90_dt_us, min_spin_us, max_spin_us))`.
`SpinConfig` defaults to a multiplier of 1.25 and bounds of 500–2,000 µs.
The first dispatch uses the minimum. `end_round()` immediately publishes zero,
retains the history and excludes the idle gap from the next sample.

Workers check the epoch and budget between pause hints and yield every 16 hints
to let a producer sharing the CPU run. On x86, `use_tpause = true` requests
short `_tpause` waits when CPUID reports WAITPKG. Otherwise x86 uses
`_mm_pause`. Other architectures yield. Check `tpause_enabled()` at runtime.

The wake protocol uses lock-free 32-bit atomics. The producer advances the
epoch before checking the waiter count. A worker registers before rechecking
the epoch. Sequential consistency orders these two pairs of operations, so
either the producer sees the waiter and calls `notify_all()` or the worker
sees the change. `wait(old_epoch)` checks the value again when parking.
Every worker must acknowledge the current job before the next publication,
so the epoch cannot wrap past a stalled worker. Completion uses a separate
acquire-release countdown. Parked workers have no polling timer.

## Build and verify

Requires CMake 3.20+ and C++20 atomic wait support. The commands below use the
workspace build wrapper. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/spin_park_bench 3 100 --tpause

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSPIN_PARK_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For MSVC 19.44 use `--config Release` on the build and `-C Release` on CTest
with a multi-configuration generator. Combined sanitizers require GCC or Clang.
For a library-only build set `BUILD_TESTING` and `SPIN_PARK_BENCHMARK` to `OFF`.

Nine tests passed on Linux with GCC 13.3 and Clang 18 Release and GCC ASan/UBSan.
They cover timing, boundaries, fan-out, numerical parity, idle behavior,
exception recovery, allocation counting and two stress runs. Each stress run
checked 55,001 burst/idle/burst cycles, including 5,000 immediate redispatches.
The four- and eight-worker runs checked 1,320,036 callbacks in total per build.

## Release measurements

One Linux x86-64 run with GCC 13.3, four logical CPUs, three workers and 100
rounds. WAITPKG was unavailable, so both spin modes used `_mm_pause`. Latency
runs from submission to each worker's callback. Each round follows 4 ms idle
with eight submissions. Target gaps alternate every ten rounds between
0.5–0.75 ms and 1–2 ms. Throughput uses 10,000 back-to-back no-op dispatches.

| Mode | Dispatches/s | Active p50 / p95 / p99 (ns) | After idle p50 / p95 / p99 (ns) |
|---|---:|---:|---:|
| Condition variable | 46,816 | 17,300 / 25,200 / 31,990 | 20,170 / 30,220 / 42,460 |
| Fixed 2 ms spin | 1,279,725 | 760 / 13,180 / 17,310 | 20,580 / 26,360 / 32,750 |
| Adaptive | 1,317,282 | 790 / 14,540 / 18,130 | 20,150 / 29,290 / 38,680 |

| Mode | Process CPU in first 10 ms idle | Process CPU in next 1 s | Steady CPU |
|---|---:|---:|---:|
| Condition variable | 12.2 µs | 20.2 µs | 0.0% |
| Fixed 2 ms spin | 6,020.8 µs | 18.9 µs | 0.0% |
| Adaptive | 60.2 µs | 18.6 µs | 0.0% |

Fixed spin expires naturally. Only adaptive receives an explicit idle signal.
The benchmark checks that every spin-pool worker is registered for parking and
steady process CPU is below 0.05% of one core. The displayed 0.0% is rounded.
Scheduling, timer resolution and background load affect these measurements.
