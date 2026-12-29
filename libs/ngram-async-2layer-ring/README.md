# ngram-async-2layer-ring

A standalone MIT C++20 library for overlapping storage reads, device staging and compute. Each slot has a host buffer and a device buffer. At depth three, layer L can compute while L+1 stages and L+2 reads. The included CPU implementation uses ordinary memory for both sides.

## Build and verify

Use CMake 3.20+ and a C++20 toolchain with atomic wait and lock-free 64-bit atomics. The only runtime requirements are the standard library and platform threads. The commands use the workspace's build-slot wrapper. Outside that environment, omit the wrapper.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/ring_bench
```

For a multi-configuration MSVC build, select `--config Release` when building and `-C Release` when testing. For GCC or Clang on Linux, repeat the build and tests in `build-asan` with `-DCMAKE_BUILD_TYPE=Debug -DNGRAM_SANITIZE=ON` for ASan and UBSan. Use a separate tree with `-DNGRAM_TSAN=ON` for ThreadSanitizer.

The nine tests cover slot transitions, event ordering, recovery, bounds, exact timing against an independent schedule, heap allocations, threaded payload checks, six-worker contention and concurrent flushes.

## Run a round

Link the CMake target `ngram::ring`. Implement `ngram::CpuOperations` with synchronous `read`, `stage` and `compute` methods. Each method has a dedicated worker and must finish using its spans before returning. See [the benchmark](bench/ring_bench.cpp) for a complete example.

```cpp
#include <ngram/pipeline.hpp>

ngram::RingMetrics process(ngram::CpuOperations& jobs) {
    ngram::CpuBackend cpu;
    ngram::TwoLayerPrefetchRing ring(cpu, 3, 4096);
    return ngram::run_threaded(ring, jobs, 0, 128, 2);
}
```

The last three arguments select the first layer, layer count and lookahead. The oldest unfinished layer anchors a window of one, two or three layers for lookahead 0, 1 or 2. Each round takes exclusive control of an empty ring and resets its metrics. Slot storage is allocated once at construction. Claims, completions and scheduling require no per-layer allocations. `run_threaded` creates and joins its workers once per round.

For an external queue, implement `ngram::Pipeline` and call `run_pipeline`. Dispatch promptly and signal each work item's `done` event once the operation actually finishes. The single-threaded `SimBackend` accepts `done.signal(delay)` in virtual ticks. Its `wait_any` advances to the earliest scheduled event in the set. The [timing test](tests/test_parity.cpp) demonstrates this interface.

## Ownership and recovery

```text
Free -> Reading -> ReadDone -> Staging -> Ready -> Consuming -> Free
```

For changing predictions, drive the ring directly with `try_read`, `try_stage` and `try_consume`. Each returns an optional work item. An empty result means the claim is unavailable. The ring serializes metadata updates with a mutex. Buffer access, event signaling and waiting happen outside that lock.

* `HostIoEvent` publishes the host bytes. `DeviceStageEvent` publishes the staged bytes. `ComputeDoneEvent` releases both buffers for reuse. CPU events use release/acquire publication, lock-free atomic tickets and C++20 wait/notify. A stale or duplicate signal returns false.
* The `buffer_reuse_after_compute_done` invariant also holds across `discard(layer)`, `skip_to(first_kept)` and `flush()`. These hide invalid predictions immediately. ReadDone and Ready slots become free at once. Active owners must still signal after their last access, even on cancellation. The next claim, inspection or `poll()` reclaims completed slots.
* A replacement can use another slot while the old request drains. Stop using a span before signaling. Keep the backend and ring alive until all callbacks and waiters have returned.

## Release benchmark

Each cell gives **round latency / stall percentage** from the median of five Linux CPU runs with GCC 13.3. Each round processes 128 layers through three slots with 4 KiB per buffer, 150 µs staging and 300 µs compute. The ratio is read time divided by compute time. Workers fill, copy and check bytes, then busy-wait for the rest of each synthetic service budget. All three modes use the same workers. Timing includes pipeline fill and drain and excludes worker setup and teardown.

| Read / compute | Synchronous | One ahead | Two ahead |
| ---: | ---: | ---: | ---: |
| 0.25 | 76.03 ms / 44.82% | 41.42 ms / 0.66% | 41.52 ms / 0.64% |
| 0.75 | 95.59 ms / 56.11% | 48.95 ms / 13.22% | 53.49 ms / 0.82% |
| 1.00 | 105.33 ms / 60.21% | 53.46 ms / 21.55% | 50.27 ms / 5.10% |
| 1.50 | 124.78 ms / 66.44% | 62.91 ms / 33.66% | 61.01 ms / 21.14% |
| 2.00 | 143.88 ms / 70.87% | 79.98 ms / 48.16% | 80.01 ms / 48.26% |

The benchmark also prints layers per second, hit rate, utilization and deterministic simulation results. At equal read and compute times, two ahead reached 2,546.36 layers/s with an 85.94% hit rate. At 0.75, one ahead finished sooner despite more stalls. CPU scheduling and contention affect wall time. The simulator isolates the scheduling model from that variability.

A hit means the first compute claim for an admitted layer succeeded. Stall cycles accumulate from the first unsuccessful claim until consumption, once per consumed layer. CPU cycles here are elapsed nanoseconds. Stall percentage divides accumulated stalls by round time for a single consumer. With multiple independent consumers, their waits can overlap. Utilization is the time-weighted fraction of slots reserved until reclamation.
