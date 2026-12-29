# win-pin-ram-pressure-mon

A dependency-free C++20 library for controlling a locked cache on Linux and
Windows. It samples RAM and commit headroom, admits pin reservations and selects
a cache tier. Your cache owns the pages and performs locking, unlocking and I/O.
The defaults target a 96 GiB workstation. See [LICENSE](LICENSE) for the MIT terms.

## Policy

All sizes are unsigned byte counts. The default ceiling is
`min(64 GiB, max(0, avail_phys - 12 GiB))`. Pressure uses the lower of available
physical memory and remaining commit space, with overcommit counted as zero
headroom. Only `PinnedLocked` admits positive reservations within the ceiling.

| Pressure | Enter at or below | Leave at or above | Target |
| --- | ---: | ---: | --- |
| Soft | 20 GiB | 24 GiB | `PageableTier25` |
| Hard | 12 GiB | 16 GiB | `ColdStorage` |

One sample can cross both thresholds. Startup and failed samples select cold
storage with a zero ceiling. Recovery uses the exit thresholds. Set
`PinBudgetConfig` for other host sizes. The constructor requires
`hard_enter < hard_exit < soft_enter < soft_exit`.

## Integration

Use `add_subdirectory` and link `pin_mon::pin_mon`. Call `poll` from one periodic
sampling loop. Choose a cadence that can follow your allocation bursts. The
ceiling applies to the latest sample and other processes can consume RAM between
samples.

```cpp
#include <pin_mon/pin_budget_controller.hpp>

pin_mon::HostRamSampler host;
pin_mon::PinBudgetController budget;

template<class Cache>
bool refresh(Cache& cache) {
    const auto plan = budget.poll(host);
    cache.set_tier(plan.tier);
    if (const auto bytes = plan.bytes_to_downgrade()) {
        const auto unlocked = cache.demote(bytes, plan.fallback_tier());
        return budget.release_pin(unlocked);
    }
    return true;
}
```

- Workers call `try_reserve_pin(bytes)` before locking. On rejection, use
  `snapshot().fallback_tier()`. On lock failure or after unlocking, call
  `release_pin(bytes)` exactly once. A zero-byte request succeeds. Over-release
  returns false and leaves the count unchanged.
- A lower ceiling blocks new admissions above it. Existing pins stay charged
  until released. Demote the excess to pageable memory, or all pins when soft
  or hard pressure applies. In the example, `demote` returns bytes actually
  unlocked. Recheck `snapshot()` for remaining work after partial progress.
- A short atomic-flag guard serializes updates, reservations, releases and
  snapshots. OS reads run outside the guard. The hot paths allocate no heap
  storage. Snapshots report `current_pinned`, `peak_pinned`, `rejected_attempts`
  and `downgraded_bytes`. Only releases satisfying a live downgrade request
  contribute to the last counter. Repeated samples never charge the same pins.

## Telemetry

`HostRamSampler::sample()` returns an optional `HostRamSample`. Linux reads
`MemTotal`, `MemAvailable`, `CommitLimit`, `Committed_AS` and `Mlocked` from
`/proc/meminfo`. Windows uses `GlobalMemoryStatusEx` and derives commit usage
from total minus available page-file capacity as visible to the process.

Linux `Mlocked` measures system-wide locked pages and can omit driver pins.
Windows has no locked-byte gauge in this call. There, and when `Mlocked` is
missing, `pinned_bytes` uses the tracked bytes passed to `sample` (zero by
default). `poll` supplies the controller's count. Telemetry never changes pin
ownership. For replay, pass `MockRamSampler` a span of samples that outlives the
sampler. Exhaustion produces a failed reading.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. The commands use this workspace's
`oss-build-slot` scheduler. Omit that prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPIN_MON_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/pin_mon_bench
```

For multi-configuration Windows builds use `--config Release` and test with
`-C Release`. The combined ASan/UBSan option targets GCC and Clang. Eight CTests
cover both telemetry conversions, caps, hysteresis, integer boundaries, 100,000
reference-model steps, concurrent bursts, racing cap changes and allocation counts.

## Measured Release run

Linux x86-64, GCC 13.3, 5.786 GiB visible RAM. The OS latency run took 2,000
samples after 64 warmups. Throughput is the median of five runs of one million
64 KiB reservation/release pairs, counting two operations per pair.

| Measurement | Result |
| --- | ---: |
| OS sample mean | 9.851 µs |
| OS sample p50 / p95 / p99 | 9.660 / 9.810 / 16.850 µs |
| One worker | 368.22 million ops/s |
| Four workers, aggregate | 306.10 million ops/s |

The benchmark simulates a separate 96 GiB host and a 48 GiB cache using byte
counts. Physical and commit pressure drove the cache into cold storage twice.
It recovered to 48 GiB pinned, with 88 GiB downgraded cumulatively, six rejected
attempts and zero bytes outstanding after the final release.
