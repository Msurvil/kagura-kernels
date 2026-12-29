# mixed-tier-vram-vision-plan

An MIT-licensed C++20 library for sharing up to **24 GiB (24,576 MiB)** between a resident language model and an on-demand vision encoder. It has no external dependencies. The planner accounts for capacity and returns movement counts. The runtime owns the GPU allocations, paged KV storage and expert LRU order.

## Budget and policy

Enter whole MiB, rounding each allocation up. The ceiling may be lowered. Static memory includes non-expert weights, the static expert core, runtime scratch and OS/driver headroom. The charged total is

```text
static + resident KV pages × page size + dynamic slots × slot size
       + active encoder weights + active encoder activations
```

`solve_eviction` minimizes **MiB released** while keeping at least `min_active_kv_pages` and `min_dyn_slots`. Equal releases favor fewer offloaded KV pages. For each feasible page count the solver needs only the minimum covering slot count. It skips repeated slot counts and searches at most one exchange period. For sizes `p` and `s` with greatest common divisor `g`, replacing `s/g` pages by `p/g` slots preserves MiB. An earlier feasible page count therefore wins any repeat. All accounting uses integers. Planner operations are allocation-free and `noexcept`.

## Example

```cpp
#include <vision_plan/planner.hpp>

int main() {
    using namespace vision_plan;
    constexpr Config config{
        .fixed = {12288, 5120, 768, 1024},
        .kv_page_mib = 8, .dyn_slot_mib = 64,
        .min_active_kv_pages = 160, .min_dyn_slots = 12,
        .regrow_delay_turns = 1
    };
    auto result = DualWorkloadPlanner::create(config, {320, 42}, {1024, 512});
    if (!result.planner) return 1;
    auto& planner = *result.planner;

    const auto plan = planner.begin_vision({896, 452});
    if (!plan.status.ok()) return 2;
    // Offload plan.kv_pages_to_offload pages and drop the
    // plan.dyn_slots_to_shrink least recently used slots here.
    if (!planner.activate_vision().ok()) return 3;
    const auto active = planner.snapshot().total_mib();
    // Run image prefill and release all transient memory here.
    if (!planner.finish_vision().ok()) return 4;
    const auto hold = planner.text_turn();
    const auto restore = planner.text_turn();
    return active == 24572 && hold.status.ok() && restore.status.ok()
           && restore.kv_page_delta == 1 && restore.dyn_slot_delta == 19 ? 0 : 5;
}
```

The initial 24,448 MiB leaves 128 MiB free. A 1,348 MiB image needs another 1,220 MiB. Releasing one page and 19 slots frees 1,224 MiB, leaving 4 MiB spare during prefill.

| Phase | Runtime contract |
| --- | --- |
| `TextOnly` | `text_turn(target)` changes the desired residency. Apply negative deltas before positive ones. |
| `VisionPrefillShrink` | `begin_vision(peak)` returns required releases. The snapshot still charges the prior residency. Complete the releases before calling `activate_vision()`. To cancel, undo any releases first, then call `cancel_vision()`. |
| `VisionActive` | The snapshot charges the reduced residency and full vision peak. Call `finish_vision()` only after freeing the encoder. |
| `PostVisionRegrow` | For `regrow_delay_turns` text turns, trims apply but growth waits. The next text turn restores the latest target. A new image can use the reduced residency immediately and restarts the delay on completion. |

Serialize calls per planner. Apply each successful text plan before the next call. Omitting the text target reuses the last one. Delay zero allows regrowth on the first text turn.

`create` checks text residency and an optional design peak. Every image is checked again. Rejected calls leave state unchanged. `Diagnostic::code` identifies the failed check and `shortfall_mib` gives its exact deficit. For `VisionOverBudget` this is the excess **at both floors**. For `BelowFloor` it is the missing capacity in deficient tiers. Invalid sizes, ceiling and transitions report zero shortfall.

## Build and verify

Link the CMake target `vision_plan::vision_plan`. The commands below use the workspace build wrapper. Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DVISION_PLAN_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/vision_plan_bench
```

Seven CTests cover accounting, transition ordering, diagnostic boundaries, exhaustive solver parity, burst hysteresis, 2,048 seeded sequences of 96 turns and C++ heap allocation counting across 10,000 cycles. The sanitizer option enables ASan and UBSan together on GCC or Clang.

## Measured Release results

Linux x86-64, GCC 13.3.0. The fixed trace has 4,096 images of 820–1,536 MiB separated by one or three text turns, with 12 MiB KV pages and 80 MiB expert slots. Latency is the median per-call time across 512 batches of `begin_vision` on saved pre-image states. State preparation and GPU transfers are outside the timing. Utilization is the modeled active charge including headroom divided by 24,576 MiB.

| Delay in text turns | ns/solve | Million solves/s | Peak | Mean | Shrinks | Regrows | Pages offloaded | Slots removed | MiB released | MiB restored |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30.67 | 32.60 | 100% | 99.9940% | 4,096 | 4,096 | 38,972 | 48,242 | 4,327,024 | 4,327,024 |
| 1 | 18.54 | 53.94 | 100% | 99.3544% | 1,888 | 1,022 | 15,220 | 13,163 | 1,235,680 | 1,235,680 |

On this trace, waiting one text turn reduced capacity released and restored by 71.44% while lowering mean utilization by 0.64 percentage points. Churn counts cover one trace. Timing varies by machine.
