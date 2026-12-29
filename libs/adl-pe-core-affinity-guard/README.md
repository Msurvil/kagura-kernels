# adl-pe-core-affinity-guard

A standalone MIT-licensed C++20 library for keeping worker threads off the last
few efficiency cores. It uses the standard library and native OS calls.
Other applications and the compositor remain free to use those CPUs. Affinity
alone cannot guarantee a UI latency bound.

## Use in a worker pool

Add this directory with `add_subdirectory` and link `adl::affinity`. Detect
once on a thread with the intended CPU access. Pass the plan to each worker
and keep its guard alive for the duration of the work.

```cpp
#include <adl/affinity.hpp>

const auto plan = adl::detect_topology().plan(4);

std::error_code worker(const adl::affinity_plan& policy, void (*run)()) {
    adl::affinity_guard guard(policy.workers);
    if (!guard.active()) return guard.error();
    run();
    return guard.restore();
}
```

On an 8P+12E machine with P threads numbered 0–15 and E cores 16–27,
`plan(4)` leaves 0–23 for workers and reserves 24–27. Check
`plan.reserved_cores` if a minimum reservation is essential.

- Each physical core is ordered by its lowest visible logical CPU ID. A
  reservation takes the last `min(reserve_e_cores, E count)` E cores with
  all their visible SMT siblings. Zero keeps every CPU available.
- Linux reads `cpu_capacity` under `/sys/devices/system/cpu/cpu*/` and groups
  siblings using `topology/core_cpus_list` or `thread_siblings_list`.
  Masks support CPU IDs 0–8191. Windows uses `GetLogicalProcessorInformationEx`
  and `EfficiencyClass`. On multi-group Windows hosts the library reports
  `operation_not_supported` because the primary group can omit part of a
  thread's original affinity.
- With distinct scores, the lowest tier is E and the highest is P. Intermediate
  tiers stay in the worker mask. Missing, inconsistent or uniform scores and
  unreliable sibling lists disable reservation. For an explicit layout, use
  `adl::topology t({{{0, 1}, 1024}, {{2}, 512}, {{3}, 512}})`.
  Empty layouts, empty cores, duplicate IDs and out-of-range IDs throw.
- Detection and `current_affinity()` can throw `std::system_error`. Planning
  and guard operations allocate no heap storage. The guard intersects the
  request with the calling thread's current mask. An empty intersection
  returns an inactive guard with `invalid_argument`. Nest in LIFO order on
  the same thread. Scope exit restores the previous mask, including during
  unwinding. Explicit `restore()` reports errors and the destructor retries
  a failed restore. Refresh the snapshot after hotplug or cpuset changes.
  Linux child threads inherit the creator's mask.

## Build and test

Use CMake 3.20+ and a C++20 compiler. The commands use this workspace's
`oss-build-slot` semaphore. Outside this workspace the prefix is optional.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
```

For the library alone, configure with `-DADL_BUILD_BENCHMARK=OFF -DBUILD_TESTING=OFF`.
Linux GCC 13 and Clang 18 passed 20 tests in Release. Clang also passed all
20 with `-fsanitize=address,undefined -fno-sanitize-recover=all`. The allocation
audit observed zero C++ allocations in 1,000 plan/apply/reject/restore cycles.
The MinGW x64 build passed 17 tests under Wine 9. Native MSVC was unavailable.

## Scheduling jitter

```sh
./build-rel/adl_jitter --samples 3000 --period-us 1000 --workers 4 --reserve 1 --simulate-e 1
```

The probe sleeps until periodic deadlines on the same CPU in both runs.
Workers start before probe pinning and run a continuous byte dot product.
The benchmark warms up for 100 ms, records wake-up lateness in microseconds,
and counts skipped deadlines separately. Percentiles use nearest rank.

Measured on Linux 6.8, KVM, four Ryzen 7 5800X vCPUs, GCC 13 Release, AVX2.
The host exposed no capacity scores. The command above labeled CPU 3 as E
for both runs and applied real OS affinity. These measurements describe
one virtualized run. They do not predict latency on physical hybrid hardware.

| Worker access | CPUs | p50 µs | p95 µs | p99 µs | Max µs | Missed |
|---|---:|---:|---:|---:|---:|---:|
| Shared with probe | 4 | 56.14 | 1991.37 | 2992.97 | 15347.23 | 383 |
| CPU 3 excluded | 3 | 60.49 | 63.52 | 113.75 | 4101.81 | 25 |

Omit `--simulate-e` to use detected classes. With no reservation only the
shared run executes. The x86 workload selects scalar, AVX2 or AVX-VNNI at
runtime with OS state and CPUID checks. Scalar and AVX2 matched 64-bit
reference sums. AVX-VNNI compiled but was unavailable on this CPU.
