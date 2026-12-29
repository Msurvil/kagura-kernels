# mixed-tier-verify-wave-split

A standalone MIT C++20 library for planning speculative verification on 1–8 tokens. It uses caller-owned storage, has no dependencies beyond the standard library, and allocates no heap memory during planning or latency estimation.

## Use

Link `wave_split::wave_split` after adding this directory with `add_subdirectory`.

```cpp
#include <wave_split/latency.hpp>

int main() {
    using namespace wave_split;
    const ExpertId routes[]{1, 2,  1, 3,  4, 5,  4, 6,  2, 6};
    const ExpertId pinned[]{1};
    Planner<> planner;
    auto plan = planner.split({routes, 5, 2, pinned}, 3, Algorithm::set_cover);
    if (plan.status != Status::ok) return 1;
    auto time = estimate_layer(plan);
    return time && plan.waves.size() == 2 && plan.fetches == 5 ? 0 : 1;
}
```

`Batch{routes}` defaults to M = 5 and K = 8. Supply exactly M × K token-major 32-bit IDs. K must be positive and can exceed the slot count. `Planner<MaxTopK>` defaults to 32 and reserves space for 8 × MaxTopK routes. A zero slot budget, invalid dimensions, malformed input or unknown algorithm returns an error status with empty views. Use one planner per concurrent operation. Views expire at its next split or destruction.

Each bit i in `tokens` assigns the expert to token i. Repeated IDs within one token form one pair. Process `plan.resident` once for pinned experts outside the dynamic budget. Then execute `plan.waves` in order, fetching each assignment with `fetch == true` into its physical `slot`. A retained assignment keeps its preceding slot. Slots are unique per wave and always below `dyn_vram`. Tokens may accumulate partial results across waves.

## Scheduling guarantees

For C distinct cold experts and S slots, every schedule needs at least C fetches and ⌈C/S⌉ waves. Both optimized algorithms assign each expert's entire token mask once and fill all nonfinal waves, attaining both bounds. An all-resident batch needs zero waves.

- `token_order` takes the longest contiguous prefix that fits, retaining shared experts across adjacent waves. This minimizes waves subject to token order. Later revisits after eviction can require reloads and extra waves.
- `frequency` packs experts by descending number of requesting tokens, breaking ties by first occurrence.
- `set_cover` (default) searches subsets of unfinished tokens in the routing graph. It chooses the most tokens that can finish now, then the least expensive union of experts, then the lowest token mask. Remaining space follows frequency order. At most 255 nonempty token subsets are considered per wave. This secondary objective is local to the wave.

## Latency model

`estimate_round` sums a span of live layer plans. `estimate_layer` handles a single plan. The estimate is launch time plus transfer time plus pair compute time minus hidden time. One transfer stream feeds one compute stream in assignment order. Pinned work is ready in the first wave, retained work in its current wave, and newly fetched work upon arrival. Each transfer can hide at most the ready compute backlog. Waves and layers have barriers. An all-resident layer pays only compute time.

Default `Costs` use 1 MiB per fetch, 32 decimal GB/s, 3 µs per wave and 5 µs per pair. The overlap fraction scales ideal hidden time from 0 to 1 (default 1). Invalid plan status, invalid costs or overflow return `std::nullopt`. Estimates exclude host planning time.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. The commands below use the workspace build wrapper. Omit `oss-build-slot` on systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DWAVE_SPLIT_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
./build-rel/wave_split_bench
```

For a multi-configuration generator, select `--config Release` at build time and `-C Release` at test time. Combined ASan and UBSan require a compatible GCC or Clang toolchain.

## Release benchmark

The benchmark sweeps M = 1–8 and S = 12–32 at K = 8 and 16. Each configuration uses 32 layers sampled from 128 experts, with eight pinned and no within-token duplicates. The generator uses seed `7901 + 100*K + M` and shares inputs across capacities and algorithms. Use `--csv` for all 1,008 rows. Planning time is the median of five runs of 512 splits per configuration, excluding generation and modeling.

Measured on Linux with GCC 13.3 in Release. Grid rows average the 168 configurations per K. Percentage reductions compare aggregate counts with token order. Reloads count fetches beyond the first per cold expert, and a zero baseline gives `n/a`. The last column models a 32-layer round with default costs.

| M / K / S | Algorithm | ns/layer | Waves/layer | Reloads/layer | Reload reduction | Fetch reduction | Modeled ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Grid / 8 | token_order | 192.76 | 2.034 | 0.526 | 0% | 0% | 31.55 |
| Grid / 8 | frequency | 287.36 | 1.920 | 0 | 100% | 1.78% | 30.97 |
| Grid / 8 | set_cover | 643.49 | 1.920 | 0 | 100% | 1.78% | 30.97 |
| Grid / 16 | token_order | 359.74 | 3.676 | 6.740 | 0% | 0% | 61.72 |
| Grid / 16 | frequency | 497.53 | 3.003 | 0 | 100% | 11.63% | 54.53 |
| Grid / 16 | set_cover | 1045.29 | 3.003 | 0 | 100% | 11.63% | 54.48 |
| 5 / 16 / 23 | token_order | 395.98 | 3.688 | 4.625 | 0% | 0% | 66.81 |
| 5 / 16 / 23 | frequency | 548.26 | 2.969 | 0 | 100% | 7.36% | 61.77 |
| 5 / 16 / 23 | set_cover | 854.18 | 2.969 | 0 | 100% | 7.36% | 61.77 |

At M = 5, K = 8 and S = 22–24, all three averaged two waves with zero reloads. Token order was fastest to plan there. At K = 16, both optimized schedules reduced total fetches by 6.34–8.23% across the same ceilings.
