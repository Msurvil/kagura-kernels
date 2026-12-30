# serve-prefix-batch-router

A standalone C++20 continuous-batching scheduler with a token trie and a bounded KV-cache model. The library has no external dependencies. It schedules prefill and tracks live demand through completion. It does not run a model or store KV tensors.

## Using the router

Link the CMake target `prefix_router`. Serialize calls on one router and use nondecreasing millisecond timestamps for successful admissions and dispatches.

```cpp
#include <prefix_router/prefix_batch_router.hpp>
#include <array>

namespace pr = prefix_router;

int main() {
    pr::PrefixBatchRouter router;
    const std::array<pr::Token, 3> a{10, 20, 30}, b{10, 20, 40};
    if (router.enqueue({1, a}, 0) != pr::Status::ok ||
        router.enqueue({2, b}, 0) != pr::Status::ok) return 1;

    std::array<pr::Dispatch, 2> out{};
    const auto batch = router.dispatch(1, out);
    if (batch.status != pr::Status::ok || batch.count != 2) return 1;
    // Ordered prefill computes three tokens for the first job and one for the second.
    for (const auto& item : out) {
        if (router.complete(item.id) != pr::Status::ok) return 1;
    }
    return 0;
}
```

- `enqueue` consumes the token span immediately. Empty prompts are valid. Live IDs must be unique. `max_requests` counts waiting and active work together. Handle `full` with backpressure.
- `dispatch` fills up to the output span size. Each selected prompt publishes its computed prefixes before the next selection, including within a batch. `complete` releases an active slot after decode. A cached prefix can outlive its last user.
- `score` reports the longest prefix shared with another live request or the cache, eviction risk, wait age, priority tier and actual resident length. Only resident tokens count as savings. For tenant isolation, use distinct routers or include a tenant-specific first token in the cache key.

## Scheduling and cache

| Policy | Selection |
| --- | --- |
| FCFS | Oldest admission first. |
| LPM | Longest resident match, then admission order. |
| PrefixAwareFair | Protect deadlines first. Otherwise continue the previous prompt's deepest resident group with waiters, including across batches. Without a group, choose the longest resident match, then higher eviction risk. On a cold cache, prefer the longest shared live prefix. Remaining ties favor greater age, higher tier, then admission order. |

A resident token needs all its ancestors. When over capacity, evict the leaf with the fewest live consumers, breaking ties by least recent prefill. A new token can itself lose this comparison. Risk is an ordinal proxy for this pressure, zero on a miss and `max_requests + 1 - live_consumers` at the deepest hit.

Construction reserves storage proportional to `max_requests * (max_prompt_tokens + 1) + kv_capacity_tokens`. The hot path has no heap allocations. Compressed binary radix trees index IDs, child tokens, waiters, prefix winners and eviction candidates. Each lookup or update is bounded by a fixed key width, at most 320 bits. Each request touches its own path and evicts at most one token per new token. Enqueue, dispatch per request, scoring and completion take O(L + 1) work for prompt length L, independent of queue length.

### Fair wait guarantee

Let **Q** be `max_requests`, **B** be `guaranteed_batch_size`, **D** be `dispatch_interval_ms` and **W** be `max_wait_ms`. Fair mode requires positive Q, B and D and **W ≥ ceil(Q / B) × D**. Invalid configurations throw at construction. While work waits, dispatch successfully within D ms of the first arrival and at least every D ms thereafter. Supply room for at least `min(waiting(), B)` results. An undersized span returns `insufficient_batch` without changing the queue.

The bound covers admission to dispatch. For a request at FIFO position p starting at 1, its reserved drain time is `ceil(p / B) × D`. This fits at admission. If R requests will remain after this batch, the scheduler serves oldest first while the oldest age plus `ceil(R / B) × D` reaches or exceeds W. Once below that threshold, even the last survivor can drain before the oldest deadline. If the whole batch runs FIFO, every survivor moves forward by at least B positions, covering the elapsed interval. Later arrivals cannot take a reserved position. This preserves the bound even under continuous higher-priority traffic. A stalled caller can miss it. `statistics().late_dispatches` counts actual overruns.

## Build and verify

Use CMake 3.21 or newer and a C++20 compiler. The commands below use the workspace build-slot wrapper. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/prefix_router_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPREFIX_ROUTER_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Nine CTests cover lifecycle, policies, deadlines, eviction, boundaries, deterministic scan-model parity, allocation counts, path visits and simulation arithmetic.

## Measured Release replay

Each batch has up to eight requests. Simulated TTFT includes queue wait, one ms for the first decode step and `ceil(batch_misses / 256)` ms for ordered prefill. Percentiles use nearest rank. Saved is reused tokens divided by all prompt tokens. Hit is the share of requests with at least one reused token. Host throughput times the replay, excluding trace generation and router construction, and varies by machine.

- **Tenant bursts** replay 3,072 requests with seed 20261229, 16 tenants, shared system and document prompts, four-turn agent histories, independent lookups and isolated traffic. Each of 32 waves admits 96 requests over 12 ms. Cache capacity is 2,048 tokens and the wait bound is 270 ms.
- **Sustained hits** replay 2,048 related requests at eight per 2 ms plus 32 isolated arrivals. Cache capacity is 256 tokens and the wait bound is 20 ms.

| Trace | Policy | Saved | Hit | TTFT p50 / p99 ms | Max wait ms | Late | Host req/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bursts | FCFS | 31.64% | 62.57% | 50 / 107 | 110 | 0 | 81,989 |
| Bursts | LPM | 47.89% | 72.04% | 35 / 91 | 90 | 0 | 31,202 |
| Bursts | PrefixAwareFair | 47.80% | 72.27% | 35 / 91 | 88 | 0 | 20,761 |
| Sustained | FCFS | 95.34% | 98.41% | 10 / 10 | 8 | 0 | 1,506,012 |
| Sustained | LPM | 95.34% | 98.41% | 2 / 514 | 516 | 32 | 290,717 |
| Sustained | PrefixAwareFair | 95.34% | 98.41% | 10 / 16 | 18 | 0 | 180,664 |

Fair scheduling reused 462,732 of 967,995 burst tokens. Under sustained hits it used 32 oldest-first overrides, keeping all 2,080 requests within the bound.

## License

MIT. See [LICENSE](LICENSE).
