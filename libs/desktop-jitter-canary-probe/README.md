# desktop-jitter-canary-probe

A standalone C++20 library for detecting scheduling delays. One background thread
wakes every millisecond by default. Compute threads can read a coherent jitter
snapshot and apply its worker limit at a batch boundary. The probe never changes
thread priorities or resizes a pool. Oversleep can indicate CPU oversubscription,
but power management and timer resolution can also affect it.

## Use

Link the CMake target `jitter_canary::jitter_canary`. The library uses only the
standard library and OS facilities. It requires lock-free 32-bit and 64-bit
integer atomics.

```cpp
#include <jitter_canary/probe.hpp>
#include <cstdio>

int main() {
    jitter_canary::JitterCanaryProbe probe({.min_workers = 2, .max_workers = 12});
    if (!probe.start()) return 1;
    std::this_thread::sleep_for(std::chrono::milliseconds{500});
    const auto s = probe.snapshot();
    std::printf("P99 %llu us, use %u workers\n",
                static_cast<unsigned long long>(s.p99_us), s.recommended_workers);
    probe.stop();
}
```

- `start()` resumes the current history. It returns false if the writer is
  busy and propagates thread creation failures. `stop()` and destruction join
  the timer. Stop can wait for the current period plus scheduling delay.
- With the timer stopped, call `inject_jitter(us)` once per trace entry. Replay
  runs the same update and publication code without sleeping. `reset()` clears
  history and restores the maximum worker count. Both return false if busy.
- `snapshot()` exposes the total sample count since reset, latest jitter,
  rolling percentiles and worker recommendation. Before the first tick all
  measurements are zero. Two atomic buffers and a generation check let readers
  retry across publications without locking or waiting for a paused writer.
  Recording and reading allocate no heap memory.

## Timing and control

Set `ProbeConfig::period` to 1–5 whole milliseconds. The probe measures
`max(0, actual_wake_us - target_wake_us)` on a steady clock. After a late wake
it skips missed deadlines and retains the original phase. Windows uses a
high-resolution waitable timer when available and falls back to standard sleep.

The last `window_size` samples (1–1024, default 100) live in fixed storage.
Each update maintains a sorted copy in O(window size) time. P50, P95 and P99
use nearest rank on the samples available, including during warm-up. With 100
samples, a lone spike can be above P99. Two spikes can move P99 over the limit.

The default worker range is 1–8. On the first P99 strictly above
`threshold_us` (2500), the recommendation halves, rounding down and respecting
`min_workers`. Continued overload halves it again every window. Once P99 is
at or below the threshold for `clean_windows * window_size` consecutive ticks
(default 3 × 100), the recommendation increases by one. This repeats up to
`max_workers`. A fresh crossing interrupts recovery immediately.

## Build and verify

Use GCC or Clang on Linux, or MSVC 19.44 on Windows. The commands below use
the local build scheduler. Omit the `oss-build-slot` prefix outside this
workspace. For a multi-configuration generator, select Release with
`--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/jitter_canary_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_COMPILER=clang++-18 -DJITTER_CANARY_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

## Measured performance

One Linux x86-64 Release run with GCC 13.3. Snapshot times are the median of
nine batches of two million reads, consuming all fields. Scheduling, cache
state and hardware affect the results. The 10 ns target is a throughput
measurement, with no worst-case latency guarantee.

| Measurement | Result |
| --- | --- |
| Snapshot with timer running | 1.34 ns/read, 748.2 million reads/s |
| Snapshot with timer stopped | 1.31 ns/read, 764.9 million reads/s |
| 1 ms timer, 1000 wakes in a fresh window | P50 64 µs, P95 73 µs, P99 81 µs |
| Triggering injection through snapshot, median of 1001 trials | 50 ns |

After 100 samples at 80 µs, the second 4000 µs spike cut the recommendation
from 8 to 4. It rose to 5 after 398 calm samples, including the time for the
spikes to leave P99. The injection timing measures controller processing and
publication. A live probe can only observe a stall once its thread wakes.

Licensed under the [MIT License](LICENSE).
