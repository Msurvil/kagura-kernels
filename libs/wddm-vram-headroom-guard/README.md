# wddm-vram-headroom-guard

A zero-dependency C++20 reservation guard for dedicated GPU memory. The default policy caps a 24 GiB device at 24,576 MiB and keeps 1,024 MiB free. The controller uses fixed storage and performs no GPU calls or heap allocation. [MIT license](LICENSE).

## Hard limit

Use one serialized guard per adapter and node. Round allocation sizes **up** to MiB, including allocator overhead. A batch can be booked only when

```text
tracked MiB + requested MiB + ceil(untracked bytes / 2^20) + reserve_headroom_mib
    <= min(capacity_mib, floor(local budget bytes / 2^20))
```

On Windows, include `<wddm_vram/dxgi.hpp>` and call `query_local_budget(adapter, node, tracked_usage_bytes)` with an `IDXGIAdapter3&`. It queries the WDDM local segment. Stop admission on query failure. Untracked usage is DXGI `CurrentUsage` minus bytes proven to be in both that reading and the ledger. Leave this credit at zero when unsure. Pending bookings alone do not justify credit. The portable `Budget::from_mib(local, untracked)` takes already separated values.

**The guarantee applies to the supplied snapshot.** WDDM can change budgets or page memory independently. Refresh before allocations and after reclamation, account for every allocation path, and handle driver allocation failures. Shared system RAM never increases the limit.

## Integration

Use `add_subdirectory(wddm-vram-headroom-guard)` and link `wddm_vram::guard`. Start with `Guard::create()` or pass a `Config` and existing `Reservations`. Creation returns an empty optional for invalid settings. Importing existing memory only initializes the ledger. Poll it immediately for pressure.

This helper books scratch space with one retry. The sample callback returns an optional `Budget`. The reclaim callback must complete the indicated GPU free, including any required synchronization, before returning true.

```cpp
#include <wddm_vram/guard.hpp>

template<class Sample, class Reclaim>
bool book_scratch(wddm_vram::Guard& guard, wddm_vram::MiB size,
                  Sample sample, Reclaim reclaim) {
    using namespace wddm_vram;
    const auto budget = sample();
    if (!budget) return false;
    const Reservations batch{.scratch_mib = size};
    const auto plan = guard.try_reserve(*budget, batch);
    if (plan.status == Status::ready) return true;
    if (plan.status != Status::shrink_required) return false;
    for (const auto change : plan.actions()) {
        if (!reclaim(change) || !guard.confirm_shrink(change)) return false;
    }
    const auto fresh = sample();
    return fresh && guard.try_reserve(*fresh, batch).status == Status::ready;
}
```

- `check` previews a batch without mutation. `try_reserve` books all five pools together only on `ready`. Allocate after booking. Call `release` on allocation failure or after a permanent free.
- `shrink_required` lists up to three changes in order. Evict graph cache in MiB, remove whole MoE slots, then compact whole KV tail blocks. Weights and scratch stay fixed. Each change gives the pool size before and after. Keep the decision alive while using its action view.
- `blocked` rejects the batch even at protected floors. Any actions address existing pressure only. `invalid` rejects inconsistent credit, unaligned requests or target overflow. Neither status authorizes allocation.

## Recovery

Call `poll` once per fresh control sample. It emits the same shrink plans under pressure. Confirmed shrink preserves the original target. The default policy restores KV, then MoE, then graphs. Each increase needs four consecutive samples with at least 256 MiB still free **above** the reserve after growth. The smallest supported increase across those samples wins, capped at 128 MiB. Pressure, insufficient room, reservation attempts and ledger changes restart the count.

On `regrown`, the guard has already booked one increase. Allocate only its delta. If allocation fails, call `confirm_shrink(change.reversed())` immediately. `forget_regrowth()` cancels outstanding restoration targets.

MoE and KV sizes and floors must be multiples of `moe_slot_mib` and `kv_block_mib` (128 and 16 by default). Both floors default to zero. Set them to the live minimums and import at least those amounts. Choose a positive reserve, hysteresis and sample count, with a growth step large enough for either unit.

## Build and verify

Requires CMake 3.21+ and C++20. The repository uses the `oss-build-slot` host wrapper. Outside that environment, omit the wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/guard_bench
```

The 13 suites include an exhaustive small-device hysteresis sweep, a seeded 100,000-step simulation checked against a unit-at-a-time reference, and an allocation audit over 10,000 complete shrink and recovery cycles.

### Measured latency

Median ns per `check` across nine batches of 1,048,576 calls after warmup. Linux x86-64 KVM, AMD Ryzen 7 5800X, pinned to one vCPU, Release `-O3 -DNDEBUG`. Inputs are precomputed. Timing includes consuming the results and excludes DXGI queries and GPU work. The benchmark exits unsuccessfully if any median reaches 150 ns.

| Workload | GCC 13.3 | Clang 18.1.3 |
| --- | ---: | ---: |
| Fits immediately | 6.92 | 6.06 |
| All three shrink actions | 11.10 | 12.73 |
| Blocked under pressure | 11.13 | 12.68 |
| Mixed budgets and requests | 9.71 | 10.30 |
