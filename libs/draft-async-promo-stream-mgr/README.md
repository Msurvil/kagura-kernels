# draft-async-promo-stream-mgr

A standalone MIT C++20 library for promoting experts into a speculative draft
model's slot cache. A scheduling thread submits copies and reads to independent
FIFO streams. The caller supplies the storage and two kinds of work. The library
uses only the standard library and platform threads.

## Example

Link the CMake target `draft_promo`. This example stores an expert ID in place
of a weight tensor. Each callback gets the selected physical slot.

```cpp
#include <draft_promo/cpu_backend.hpp>
#include <draft_promo/manager.hpp>

namespace dp = draft_promo;

int main() {
    struct Data { unsigned slots[2]{}; unsigned output{}; } data;
    dp::CpuBackend events;
    dp::PromotionManager manager(events, {.layers = 1, .slots_per_layer = 2,
        .max_promos_per_round = 2, .min_residency_rounds = 1});

    auto copy = manager.try_promote(0, 42, {[](void* p, dp::Access a) noexcept {
        static_cast<Data*>(p)->slots[a.slot] = a.expert;
    }, &data});
    // Schedule independent work here while the transfer runs.
    if (copy.status != dp::Status::Submitted || !events.wait(copy.fence)) return 1;

    auto read = manager.try_read(0, 42, {[](void* p, dp::Access a) noexcept {
        auto& d = *static_cast<Data*>(p);
        d.output = d.slots[a.slot];
    }, &data});
    manager.flush_and_drain();
    return read.status == dp::Status::Submitted && data.output == 42 ? 0 : 1;
}
```

## Scheduling and safety

- Start in round zero. Call `begin_round(epoch)` with increasing epochs. Each
  layer spends one promotion per accepted copy. Duplicates (`AlreadyPresent`),
  full queues (`BackendRejected`) and rejected requests consume no budget.
  The cap bounds expert count. Byte traffic also depends on expert size.
- Promotion prefers an empty slot, then the oldest eligible ready slot, breaking
  ties by slot index. Residency starts when completion is first observed.
  `begin_round` polls before advancing. Explicit eviction and replacement both
  honor the cooldown. Set `min_residency_rounds` to zero to disable it.
- `Empty → Promoting → Ready` requires a signaled transfer fence. A premature
  read returns `NotReady`, so a scheduler can use a fallback without waiting.
  Each accepted read enters or extends `Reading` until its own compute fence
  completes. The final completion restores `Ready` or frees an `EvictPending`
  slot. Pending eviction blocks new reads. An idle eligible slot evicts immediately.
- `poll()` refreshes all slots. Operations also refresh the slots they consult.
  `flush_and_drain()` waits through both streams and clears slots, budgets and
  the round counter. Fence sequences keep increasing. Destruction also drains.
- Keep the backend alive through manager destruction and callback data alive
  through completion. Use one scheduling thread. Callbacks must finish their
  memory accesses before returning and must not reenter the scheduler. Use a
  fence only with its issuing backend.

`CpuBackend` has one worker per stream, bounded single-producer queues and
lock-free 64-bit release/acquire counters. Idle workers yield. `SimBackend`
executes callbacks only on `advance_to(tick)` or `wait(fence)`, in completion
order with transfers winning ties. Only the simulator uses `Work::ticks`.
Custom `StreamEventBackend` implementations must publish submissions, acquire
completed work and honor every issued fence.

Construction reserves slots, `max_reads_per_slot` compute tickets per slot
(default 8) and two stream queues (default 256 jobs each). Scheduling and
drain allocate no heap storage internally. Lookup scans one layer. A saturated
read ring returns `ReadLimit`. Failed replacement leaves the resident intact.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands use the workspace's
`oss-build-slot` wrapper, which can be omitted on other hosts.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/promo_stream_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDRAFT_PROMO_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For MSVC multi-configuration generators use `--config Release` when building
and `-C Release` with CTest. The combined sanitizer option requires GCC or Clang.
Eight tests cover slot transitions, admission policy, event timing, drain,
bit-exact projection results, threaded hazards, allocation counts and boundaries.

## Release benchmark

One Linux GCC 13.3 run measured **11.18 ns/op** or **89.45 million ops/s**.
This is the median of seven 200,000-cycle samples after warmup. Each cycle
counts five manager calls (begin round, promote, read, evict, poll) and includes
two simulator advances with empty callbacks. Wall time varies with the host.

Replacing all 12 resident experts took **12, 6, 4 and 3 rounds** at respective
budgets of 1, 2, 3 and 4 with two rounds of residency. Raising residency to
five rounds at budget 4 took **5 rounds**. Each round allows 20 simulated
ticks and each copy costs 5 ticks.

With two alternating slots, 4,096 rounds and 10 compute ticks per round,
the benchmark measures whether the next copy finishes by the compute deadline.
Hidden time is one minus total stall ticks divided by total transfer ticks.

| Copy ticks (repeating) | Zero-stall rounds | Transfer time hidden | Ticks/round |
| --- | ---: | ---: | ---: |
| 8 | 100% | 100% | 10.00 |
| 6, 8, 10, 16 | 75% | 85% | 11.50 |

These timing scenarios use the discrete-event simulator. They make no hardware
PCIe throughput prediction.
