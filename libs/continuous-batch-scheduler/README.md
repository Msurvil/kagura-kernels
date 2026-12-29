# continuous-batch-scheduler

A dependency-free C++20 library for decode-first continuous batching, chunked prefill and KV page accounting. The caller owns model execution, token history, physical page identities and swap storage. [MIT licensed](LICENSE).

## Build and test

Use CMake 3.21+ and a C++20 compiler. The library target is `cbs::scheduler` when included with `add_subdirectory`.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_scheduler

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCBS_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The sanitizer option targets GCC and Clang. With the Visual Studio generator, run `build-release/Release/bench_scheduler.exe`.

## Scheduling loop

```cpp
#include <continuous_batch_scheduler/scheduler.hpp>

int main() {
    cbs::Scheduler scheduler({128, 16, 64, 8}); // pages, page size, token budget, slots
    cbs::Request request{42, 3, 180, 16, 32, scheduler.now()};
    if (scheduler.submit(request) != cbs::Admission::accepted) return 1;

    while (scheduler.size()) {
        const auto& batch = scheduler.plan_step();
        // Execute transfers, prefill slices and decodes here. This example simulates them.
        if (!scheduler.verify_invariants() || batch.tick != scheduler.now()) return 2;
        scheduler.complete_step();
    }
    return scheduler.free_kv_blocks() == 128 ? 0 : 3;
}
```

- Submit between steps. IDs must be unique among live requests. Arrival ticks are absolute. Each completion advances one tick, including idle steps before future arrivals.
- Each decode adds one output token and consumes KV. Admission requires a positive output limit and room for the full prompt plus maximum output in isolation. Cached prefix tokens skip computation and still occupy pages when resident. A fully cached prompt can decode immediately.
- Resident decodes run first. Remaining budget serves eligible requests by descending priority, then earliest arrival and submission. A request gets at most one entry per step. If a page or slot is needed, the lowest-ranked unscheduled residents can yield to higher ranks. Already planned work is protected. A finite queue drains, though sustained higher-priority traffic can delay other requests indefinitely.
- `plan_step()` reserves pages. Process evictions before reusing `freed_blocks`. Default `PREEMPT_RECOMPUTE` rebuilds from the cached prefix. A chunk's leading `replay_tokens` refer to previously processed prompt or output history. `PREEMPT_SWAP` emits block transfers instead. Restored pages count toward `new_blocks`.
- `complete_step()` commits the entire batch and reports completions and their freed pages. Both calls return borrowed views valid until the next call to the same method. Use one thread per scheduler. Invalid call order throws `std::logic_error`.
- `telemetry()` records time to first token (TTFT) from arrival and inter-token latency (ITL) across consecutive outputs, including stalls. Both use completion ticks. Fairness is Jain's index of completed requests' output tokens per tick from arrival to finish. Empty samples return zero.

## Measurements

One Linux run with GCC 13.3 and `-O3`. All 10 tests passed in release and with Clang 18.1 ASan + UBSan. The randomized test took 0.03 s in release for 20,000 arrival ticks per mode plus drain. Its independent page ledger returned all 16 pages after 3,222 recompute and 3,826 swap completions.

Median `plan_step()` time over 2,048 samples after 128 warmups, excluding submission and completion. Decode runs keep every request active. Mixed runs replenish the queue and allow up to half the requests to be resident.

| Live requests | Decode ns/step | Decode µs/step | Mixed ns/step | Mixed µs/step |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 300 | 0.300 | 220 | 0.220 |
| 256 | 1,280 | 1.280 | 860 | 0.860 |
| 1,024 | 5,340 | 5.340 | 3,980 | 3.980 |

The serving simulation sends 512 requests 250 µs apart, every eighth with a 1,024-token prompt. Both runs use 64 slots and charge 50 µs per step plus 1 µs per scheduled token. Whole-prompt FCFS allows 1,088 tokens per step to fit the longest prompt alongside resident decodes. Chunked prefill caps each step at 128 tokens.

| Simulated policy | Mean TTFT | Mean ITL | p99 ITL | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 0.71 ms | 236.74 µs | 1,114 µs | 154,870 |
| Chunked prefill | 7.73 ms | 174.56 µs | 178 µs | 140,483 |

On this trace, shorter steps reduce long gaps between output tokens. The extra per-step overhead increases queueing time and lowers throughput.
