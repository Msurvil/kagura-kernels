# win-wddm-vram-pressure-guard

A standalone MIT C++20 library for keeping dedicated VRAM below a WDDM budget.
It plans evictions and restoration in constant time with no heap allocation.
The application supplies budget samples and performs the memory operations.
There are no SDK or runtime dependencies beyond the C++ standard library.

## Using the guard

Link the CMake target `wddm_guard`. Keep one guard per independent budget and
call `step` once per successful query, before committing new allocations.

```cpp
#include <wddm/guard.hpp>

int main() {
    using namespace wddm;
    constexpr ReplayFrame frames[]{{4096 * MiB, 2048 * MiB, 400 * MiB}};
    ReplayBudgetSource source(frames);
    GuardConfig config;
    WddmPressureGuard guard(config);
    Residency live{12, 64, true};
    source.set_workload_bytes(config.resident_bytes(live));
    VramBudget sample{};
    if (!source.query(sample)) return 1;
    const auto plan = guard.step(sample, live, live, 64 * MiB);
    // Free space is 496 MiB. Evict six 64 MiB slots before admitting 64 MiB.
    return plan.can_proceed && plan.actions.evict_dyn_expert_slots == 6 ? 0 : 2;
}
```

The sample includes current residency. The third argument caps restoration
and defaults to no restoration. The fourth reserves pending bytes, excluded
from the sample. Configure the actual slot, KV page and draft costs before use.
The defaults are 64, 2 and 256 MiB respectively. All costs and
`min_headroom_bytes` must be positive. Set `regrow_above_bytes` higher than
`min_headroom_bytes`. Adjust `min_dyn_slots` and `min_kv_pages` to protect
resources that must stay resident.

| State | Decision |
| --- | --- |
| Green | Above 1,400 MiB free after pending bytes, restore draft, KV pages, then slots as they fit. Leave at least 1,400 MiB. |
| YellowTrim | Below 800 MiB, evict whole expert slots first, then offload whole KV pages. Both floors default to one. |
| RedEmergency | Repay any spill in addition to the deficit. Also entered when disabling draft as a last resort or when reclamation falls short. |
| RegrowCooldown | After pressure, hold for three consecutive epochs strictly above 1,400 MiB. Regrow on the next qualifying epoch. A lower reading or equality resets the count. |

Apply releases first. If `can_proceed` is false, defer growth even after
releasing everything the plan permits. Confirm that releases succeeded before
allocating. `actions.project(live)` assumes complete success. Feed back actual
residency on the next query, especially after partial eviction.

`VramBudgetSource::query` leaves its output unchanged on failure. Defer new
allocations until a fresh sample arrives. On Windows, `Win32BudgetSource`
accepts a context pointer and a `bool(void*, VramBudget&) noexcept` callback
without including Windows or DXGI headers. Report spill attributable to the
workload. The guard uses the larger of reported spill and usage over budget
to avoid counting the same bytes twice. Replay borrows its frame storage and
charges fixed usage, DWM and the current workload against each frame's budget.

**Sampling limit.** An unexpected 1,000 MiB jump can exhaust an 800 MiB reserve
between samples. Size the reserve above the largest expected increase during
sampling and eviction, including budget cuts. A guard cannot prevent paging
that precedes a query or recover space pinned by the safety floors.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands below use this workspace's
`oss-build-slot` wrapper. Omit that prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/wddm_guard_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DWDDM_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

Eight tests cover replay, trimming, hysteresis, integer boundaries, partial
release, parity against a unit-by-unit reference, randomized growth and
100,000 allocation-counted steps. Release and ASan+UBSan passed on Linux.
The Windows targets cross-compiled with MinGW. Native MSVC execution is unverified.

## Measured replay

The benchmark runs seeds 1–6,144 for 256 epochs each. DWM uses 200–1,200 MiB
with rises capped at 768 MiB per epoch. Context grows by 6–14 KV pages each
epoch. Both policies receive identical frames and demand. An epoch counts
once if spill occurs before intervention or after growth. The benchmark times
eight passes over recorded inputs, excluding generation and memory accounting.

| Linux x86-64, GCC 13.3 Release, median of five runs | Result |
| --- | ---: |
| Decision latency | 6.55 ns/step |
| Throughput | 152.70 million steps/s |
| Guarded spill epochs | 0 / 1,572,864 |
| Unguarded spill epochs | 971,646 / 1,572,864 |
| Unmet reservations | 0 |

An additional 1,024 test traces allow abrupt 200-to-1,200 MiB jumps with a
1,024 MiB reserve. All 7,168 simulated traces had zero guarded spill and met
their configured reserve after each decision and allocation.
