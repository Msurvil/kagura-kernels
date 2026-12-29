# prefill-slot-evict-shield

A standalone C++20 expert slot manager for layers that alternate long Prefill scans with short Decode runs. The manager maps 64-bit expert IDs to physical slot numbers. The caller owns the weights, performs transfers and serializes access to each layer. The library uses only the standard library and is MIT licensed.

## Use

Link the CMake target `evict_shield::evict_shield`. Create one manager per layer. This example reserves 90 of 128 slots for Decode and admits experts from the last eight prompt tokens.

```cpp
#include <evict_shield/slot_manager.hpp>

int main() {
    using namespace evict_shield;
    SlotManager layer({.capacity = 128, .min_decode_floor = 90, .tail_tokens = 8});
    const auto warm = layer.DecodeStep(17);
    if (warm.status != Status::Inserted || !layer.EnterPrefill(42, 1024)) {
        return 1;
    }
    for (std::size_t token = 0; token < 1024; ++token) {
        const auto route = layer.PrefillStep(1000 + token, token);
        if (route.status == Status::Blocked) {
            return 1;
        }
        // On Inserted, load expert 1000 + token into route.slot.
    }
    if (!layer.ExitPrefill()) {
        return 1;
    }
    const auto next = layer.DecodeStep(17);
    return next.status == Status::Hit && next.slot == warm.slot ? 0 : 1;
}
```

- `EnterPrefill(request_id, token_count)` starts a prompt. Supply the same zero-based token index for all experts of a token. `ExitPrefill()` returns to Decode and retains the request ID. Reuse that ID for chunks of the same request. Invalid transitions return false.
- `Hit` and `Inserted` return a slot. On replacement, `evicted` holds the previous expert ID. `Blocked`, `WrongPhase` and `InvalidToken` leave the manager unchanged and return `no_slot`. A blocked miss needs a bypass or a retry after capacity becomes available.
- `Lookup` and `Inspect` observe residency without training the policy. Pin a live slot before starting work that must survive subsequent accesses. Pins nest, and the last `Unpin` requeues the slot as newest. Unpinned slot IDs can be reused. `Erase` explicitly releases an unpinned expert, for example after a failed transfer.

## Policy and bounds

`protected_count() + scratch_count() <= capacity()` includes pinned slots. The scratch FIFO can occupy at most `capacity - min_decode_floor` slots, even on a cold start. The floor is an integer slot count. A floor above capacity throws `std::invalid_argument`. A full floor blocks all Prefill misses. Zero capacity is valid and blocks every miss.

- **DecodeProtected** can use all slots. Decode misses take free slots, then scratch, then Prefill admissions without Decode hits, then the least recent Decode entries. A second Decode reference moves a recent expert to the frequent LRU segment. Its limit is 75% of capacity rounded down, with one slot minimum for nonempty layers. Overflow demotes the oldest unpinned frequent expert. If all are pinned the newcomer stays recent.
- **PrefillScratch** rotates in FIFO order. Prefill can reclaim older admissions and Decode slots above the floor. A protected hit during Prefill leaves Decode recency unchanged. A scratch hit promotes in place only for a different request ID or a tail token. A tail miss can enter protected immediately. `Access::promoted` reports both cases. Same-request Decode hits on ordinary scratch entries leave them in scratch. Eviction forgets request history.
- Construction allocates an intrusive slot array and a linear-probing index at most half full. Backward-shift deletion closes gaps. Lookups, inserts and evictions take expected O(1) time, with O(N) worst-case hash collisions. Pinning, victim selection and phase changes take O(1) time. Operations after construction allocate nothing. `CheckInvariants()` scans the full structure for diagnostics.

## Build and verify

Requires CMake 3.21+ and a C++20 compiler. The commands use the workspace scheduler `oss-build-slot`. Omit that prefix outside this workspace. For a multi-configuration Windows build use `--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/evict_shield_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DEVICT_SHIELD_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

Eight tests cover phases, floor and capacity sweeps, promotion, pinning, ID and arithmetic boundaries, seeded parity with a timestamp model, C++ allocation counts and workload results. For a library-only build set `BUILD_TESTING=OFF` and `EVICT_SHIELD_BENCHMARK=OFF`.

## Release benchmark

Linux x86-64, Ryzen 7 5800X, GCC 13.3, 128 slots, floor 90, tail 8. Each row reports the median of seven runs of 1,048,576 operations on a full manager. Latency is elapsed time per operation. Setup, transfers and the LRU comparison are outside the timed loops.

| Shield operation | Operations/s | ns/op |
| --- | ---: | ---: |
| Resident lookup | 357,506,792 | 2.80 |
| Prefill miss with eviction | 19,891,039 | 50.27 |
| Decode miss with eviction | 19,395,902 | 51.56 |

The deterministic replay warms 64 experts twice in each policy. Each of 512 requests scans 1,024 distinct experts, then routes two experts per token for 64 Decode tokens. Of the 128 Decode references, 112 cycle over the warm set, eight revisit the prompt tail and eight are new. Each miss counts as one cold fetch.

| Policy | Prefill misses | Decode hits / accesses | Decode hit rate | Decode cold fetches |
| --- | ---: | ---: | ---: | ---: |
| Shield | 524,288 | 61,440 / 65,536 | 93.75% | 4,096 |
| Plain LRU | 524,288 | 28,672 / 65,536 | 43.75% | 36,864 |

Shield saved **32,768 cold fetches** on this synthetic trace, or 64 per request. Actual savings depend on routing locality and overlap between phases.
