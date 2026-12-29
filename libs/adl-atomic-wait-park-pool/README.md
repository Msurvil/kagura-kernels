# adl-atomic-wait-park-pool

A synchronous C++20 thread pool for repeated parallel work. It uses only the
standard library and compiler intrinsics. [MIT licensed](LICENSE).

## Use

Add the project with `add_subdirectory` and link `adl::atomic_wait_park_pool`.
Tests and benchmarks default to off when embedded.

```cpp
#include <adl/atomic_wait_park_pool.hpp>
#include <array>
#include <numeric>

int main() {
    adl::atomic_wait_park_pool pool(4);
    std::array<int, 4> values{};
    pool.begin_round();
    pool.dispatch([&](std::size_t i) { values[i] = static_cast<int>(i); });
    pool.dispatch([&](std::size_t i) { values[i] *= 2; });
    pool.end_round();
    return std::accumulate(values.begin(), values.end(), 0) == 12 ? 0 : 1;
}
```

- Choose a positive worker count. Each dispatch calls the same borrowed callable
  once per stable worker index in `[0, size())`. The caller waits for all callbacks
  and sees their writes. Synchronize any data shared between callbacks.
- `begin_round()` wakes the team with an empty dispatch. During a round, workers
  spin briefly after each job and the caller can spin for completion. A long gap
  parks the team even if the round stays open. `end_round()` and standalone
  dispatches wait for all workers to register for parking before returning.
- Control calls must be serialized. Overlap, recursion on the same pool, and
  unbalanced rounds throw `std::logic_error`. After all workers finish, the
  lowest-index callback exception is rethrown. The pool remains usable.
  Destroy it with exclusive access, including when a round is open.

The optional second constructor argument is `adl::spin_options{256, true}` by
default. The first field bounds pause iterations per gap. Zero disables explicit
spinning. On x86, CPUID leaf 7.0 ECX bit 5 enables `_tpause` with a deadline
128 TSC ticks ahead. Set the second field to `false` to force `_mm_pause` on
x86. Other architectures yield. `mode()` reports the selected path.

## Why a wake cannot be lost

Before parking, a worker sets its wake flag, then rechecks the generation.
The dispatcher increments the generation, then checks the flags and calls
`notify_all()` if any is set. These operations use `memory_order_seq_cst`.
In that single order, missing the flag puts publication before the worker's
recheck. Otherwise the dispatcher notifies, and `atomic::wait(old)` checks the
value even if notification preceded the wait. Every worker must acknowledge a
generation before the next dispatch, so the counter cannot wrap past a waiter.
Idle workers have no polling loop or periodic timer.

## Build and verify

Use CMake 3.21+ with a C++20 standard library supporting atomic wait. The
`oss-build-slot` prefix limits concurrent builds on this host and can be
omitted elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/pool_bench

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DADL_PARK_SANITIZE=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

The sanitizer option enables ASan and UBSan on GCC or Clang. Three tests each
verify 100,000 dispatches with two workers, covering standalone parking, one
round per dispatch, and mixed delays within a round. The allocation audit
counts process-wide C++ `new` calls over 10,100 successful dispatches after
construction, including aligned and array forms.

## Measured latency

Linux x86-64 KVM, Ryzen 7 5800X, GCC 13.3 Release, one worker, 256
`_mm_pause` iterations. Each run measured 10,000 dispatches per mode after
500 warmups. Times are microseconds from just before dispatch to callback
entry. The parked run adds a 100 µs sleep outside each measurement.

| Run | Round p50 / p95 / p99 (µs) | Already parked in round | Parked p50 / p95 / p99 (µs) |
| --- | ---: | ---: | ---: |
| 1 | 0.050 / 0.080 / 0.080 | 0 / 10,000 | 4.340 / 632.519 / 2838.408 |
| 2 | 7.240 / 7.280 / 13.920 | 9,672 / 10,000 | 4.060 / 8.230 / 39.600 |
| 3 | 0.130 / 0.220 / 0.250 | 1 / 10,000 | 7.440 / 17.210 / 24.490 |

`parked_workers()` samples wait registrations, including the final recheck
before blocking. All parked runs had 10,000 registrations. Scheduling can
exhaust the spin budget even between consecutive calls, as in run 2.
Open and closed idle rounds both measured **0.00%** of one CPU, rounded
from 10–28 µs of process CPU time over each two-second sample.
