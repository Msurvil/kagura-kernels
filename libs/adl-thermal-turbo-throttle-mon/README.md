# adl-thermal-turbo-throttle-mon

A dependency-free C++20 library for choosing the active size of a worker pool
from measured throughput. It tracks clock drift when the caller supplies frequency
samples. The caller owns thread scheduling, affinity and telemetry. [MIT](LICENSE).

## Use

Link `adl::thermal` after `add_subdirectory(adl-thermal-turbo-throttle-mon)`.
The library alone needs only the standard library. Tests and benchmarks default
to off when embedded.

```cpp
#include <adl/thermal_simulator.hpp>
#include <cstdio>

int main() {
    using namespace adl::thermal;
    constexpr std::uint32_t counts[] = {12, 14, 16};
    Controller control(counts, 16);
    Simulator cpu;
    for (int i = 0; i < 200; ++i) {
        const auto active = control.workers();
        (void)control.observe(cpu.next(active));
    }
    const auto best = control.best_workers();
    const auto& m = *control.metrics(best);
    std::printf("%u workers, %.2f GB/s, %+.2f%% clock drift\n",
                best, m.ewma_gb_s, 100.0 * m.frequency_drift());
}
```

For a real pool, include `<adl/thermal.hpp>`. Run exactly `workers()` workers,
join the round and call `observe({active, total_bytes, elapsed_ns, mean_mhz})`
from one coordinator. Use one wall-clock interval for the whole round.
Bytes divided by nanoseconds gives decimal GB/s. Keep the workload and worker
ordering comparable across counts. See [the live benchmark](bench/live.cpp).

- `workers()` includes temporary probes. `best_workers()` changes on
  `Event::committed`. Read `phase()` to distinguish baseline, probe and steady.
- Zero bytes, zero duration, unexpected worker count, negative or nonfinite MHz
  return `Event::ignored` without advancing the search. Omit MHz or use zero
  to preserve the last clock estimate. Supply effective MHz independently of
  throughput so memory saturation does not masquerade as a clock drop.
- Each count has its own metrics. Drift is the fractional change from its peak
  smoothed MHz, zero before clock data arrives. `reset()` clears history.
  `Monitor` also works alone for a single count. Synchronize concurrent access.

## Search policy

The default controller starts at 16 with candidates 12, 14 and 16. It skips
four rounds at startup and after a count change. Each comparison uses fresh
12-round windows with EWMA weight 0.25 on the latest observation. For windows
of at least three rounds the baseline score is bounded below by the second
lowest rate to tolerate a single stall. Reported EWMAs retain all measured rounds.

The controller tries the lower neighbor first. Its EWMA and a strict majority
of its samples must retain at least 99% of baseline. A higher neighbor must
exceed 104% on both tests. This favors fewer workers on bandwidth plateaus
and leaves a dead band against reversals. The search climbs adjacent counts
and can settle at a local optimum on a non-unimodal workload.

Steady operation rechecks after 256 rounds or four consecutive rounds with
a same-direction shift over 10% in throughput or MHz. Set `recheck_rounds`
or `change_rounds` to zero to disable that trigger. Increase `settle_rounds`
for slower thermal responses. Construction throws `std::invalid_argument` for
invalid settings. Supply 1–32 strictly increasing positive counts containing
the initial count, positive `measure_rounds`, alpha and change fraction in
(0, 1], up gain in [0, 1] and down loss in [0, up_gain / (1 + up_gain)].

## Build and verify

`oss-build-slot` is the host build semaphore. Omit the wrapper on machines
without it. Use a C++20 GCC, Clang or MSVC 19.44 toolchain with CMake 3.21+.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/thermal_bench --check
./build-rel/thermal_bench --live
```

For GCC/Clang sanitizers configure a separate Debug build with
`-DADL_THERMAL_SANITIZE=ON`. The seeded simulator advances one millisecond
per call, relaxes the clock toward a quadratic droop curve above a worker
threshold, caps bandwidth and adds bounded jitter. The convergence test covers
576 start/profile/seed combinations, reaching the expected 12, 14 or 16
workers within 80 rounds and keeping that choice for 2,000 more. Other tests
cover hysteresis, thermal shifts, recovery, numeric parity and zero allocations.

## Measurements

GCC 13.3 Release, Linux x86-64, Ryzen 7 5800X under KVM with four vCPUs.
Each row is the median of 11 batches of 1,048,576 controller updates. Counts
are from the last batch. Timing includes sample lookup, observation and decision
accounting. Samples are precomputed, excluding clock collection and worker time.

| Scenario | ns/round | Probes | Committed changes |
|---|---:|---:|---:|
| Steady, timer off | 10.00 | 0 | 0 |
| Periodic search | 9.95 | 6,316 | 0 |
| Changing thermal profile | 9.71 | 6,828 | 5,464 |

`--check` requires each median below 50 ns in the measured environment.
`--live` separately runs a persistent pool over 128 MiB per round and checks
every dot product. The benchmark dispatches scalar, AVX2 or AVX-VNNI at
runtime on x86. This host used AVX2 and finished at four workers with a
39.81 GB/s EWMA. Results depend on scheduling, hardware and system load.
