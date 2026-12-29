# moe-chunked-verify-slot-planner

A standalone MIT-licensed C++20 host library for speculative MoE verification with
1–8 tokens and top-k 1–8. It plans up to 64 routes using caller-owned storage,
with no heap allocation in planning or LRU updates. The caller handles transfers,
CPU and GPU execution, and synchronization. No CUDA SDK or external library is required.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_chunked_slot_planner

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMOE_SANITIZERS=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

Use GCC or Clang for ASan/UBSan. For MSVC 19.44 use the Visual Studio 2022
generator, build with `--config Release -j1`, and pass `-C Release` to CTest.
Link the CMake target `moe_chunked_slot_planner`. Set `BUILD_TESTING=OFF`
and `MOE_BUILD_BENCHMARK=OFF` for just the library.

## Plan one layer

```cpp
#include <moe/chunked_slot_planner.hpp>

int main() {
    std::array<moe::Resident, 2> storage;
    moe::DynamicCache cache(storage);  // S = 2
    if (!cache.seed(1, 3)) return 1;
    const std::array<moe::Slot, 5> core{0, moe::no_slot, moe::no_slot, moe::no_slot, moe::no_slot};
    const std::array<std::uint8_t, 5> cpu{0, 1, 0, 0, 0};
    moe::Batch batch{2, 3};
    batch.expert_ids[0] = {0, 2, 3};
    batch.expert_ids[1] = {1, 3, 4};

    moe::Plan plan;
    if (moe::plan_layer(batch, {core, cpu}, cache, plan) != moe::Status::ok) return 1;
    for (std::size_t w = 0; w < plan.wave_count(); ++w) {
        const auto work = plan.wave(w);
        // Load Kind::load entries, then run every assignment's masked routes.
        // Wait for all readers of this wave's slots before the next iteration.
        if (work.empty()) return 1;
    }
    cache.commit(plan);  // advance metadata after successful execution
    return plan.wave_count() == 2 ? 0 : 1;
}
```

* Keep one cache per layer. Seed occupied slots from least to most recently used.
  Keep storage exclusive to the cache. Commit once against the unchanged cache.
* Both placement tables are optional. Each supplied table must cover every routed
  ID. CPU takes precedence, core slots are separate from dynamic slots, and
  `moe::empty_expert` is reserved. Invalid input produces zero waves.
* Each expert appears once. Bit `token * top_k + k` of `token_k_mask` identifies
  a route. Accumulate contributions across waves before finishing the token.
* Wave 0 runs CPU, core and pinned dynamic hits, then fills remaining slots with
  misses. Empty slots come first, then LRU victims. Within each group, cache
  touches follow first route occurrence. Later waves reuse this dynamic slot
  order only after the previous wave finishes. No wave assigns a slot twice.

For **H** distinct dynamic hits, **U** distinct misses and **S > 0** slots, the
minimum total is `max(1, ceil((H + U) / S))`. Each wave holds at most S dynamic
experts and the planner fills every wave except possibly the last. The fast path
is `U <= S - H`. The bound `ceil(U / S)` applies to **additional** waves.
For example, 16 pinned hits and one miss need two waves in 16 slots. Zero slots
are valid when all routes use CPU or core.

## Measure a capacity budget

`moe::analyze_trace` in [reclaim.hpp](include/moe/reclaim.hpp) takes flattened
`[step][layer]` batches, one placement per layer, a capacity sweep and a
`MemoryBudget`. This offline analyzer allocates scratch storage and replays
each layer from an empty cache. A step's wave count is the maximum over its
layers. The 99% threshold uses the 99th percentile of peak distinct dynamic
demand, keeping at least one slot if any step needs dynamic work.

The [benchmark](bench/bench_chunked_slot_planner.cpp) generates 8,192 synthetic
steps across eight layers with M = 5–8 and top-k = 6–8. Per draw, 95% sample
12 core, four CPU and eight local dynamic experts uniformly, and 5% sample
all 112 dynamic experts. It rejects per-token duplicates and shifts the local
set every 32 steps. With seed 2026, 8 MiB per dynamic slot and 16 MiB per
high-precision expert, the sweep gives these per-layer savings.

| S | Single-wave steps | Max waves | Mean waves | Freed MiB | Extra core experts |
|---:|---:|---:|---:|---:|---:|
| 30 | 100% | 1 | 1.00000 | 0 | 0 |
| 22 | 100% | 1 | 1.00000 | 64 | 4 |
| 18 | 99.951% | 2 | 1.00049 | 96 | 6 |
| 16 | 99.573% | 2 | 1.00427 | 112 | 7 |

The 99% result depends on the trace. At S = 16, cold loads rise from 123,943
to 148,993 versus S = 30. Extra core capacity is the integer quotient of
reclaimed bytes and expert size. Placement stays fixed during the sweep.
Replay with your own routes, effective byte sizes and promoted experts to
measure the impact on your workload.
