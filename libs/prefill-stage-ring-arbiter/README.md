# prefill-stage-ring-arbiter

`prefill-stage-ring-arbiter` is a standalone C++20 credit arbiter for a fixed pinned staging ring. It coordinates storage-to-host IO, host-to-device copies, and compute consumption without waiting in the normal acquisition path.

## Properties

- `StageRing<N>` supports capacities from 2 through 16, with `StageRing<4>` as the default.
- Every slot follows `Free`, `IoWriting`, `IoReady`, `H2dCopying`, `DeviceReady`, `Computing`, and `Free`.
- Monotonic tickets impose FIFO priority at each stage. Per-slot generations reject stale handles after wrap-around.
- Atomic free, IO-ready, and device-ready credits prevent a producer from overwriting a live slot.
- `try_acquire_*` and `acquire_*_slot()` are non-blocking. `acquire_*_slot_for(duration)` and the nanosecond `*_bounded` helpers provide bounded polling with cancellation on `flush()` or `drain()`.
- Telemetry is stored in atomics and has a fixed occupancy histogram with no hot-path heap allocation.

The library does not own payload memory. A `SlotToken` identifies the staging buffer selected by the caller, so CUDA or platform-specific pinned allocations can remain outside this zero-dependency component.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## API sketch

```cpp
prefill_stage_ring_arbiter::StageRing<4> ring;
if (auto io = ring.try_acquire_io_slot()) {
  // Fill the selected staging slot.
  ring.mark_io_done(*io);
}
if (auto copy = ring.try_acquire_h2d_slot()) {
  // Enqueue the host-to-device copy for copy->index.
  ring.mark_h2d_done(*copy);
}
if (auto work = ring.try_acquire_compute_slot()) {
  // Consume the device data for work->index.
  ring.release_compute_slot(*work);
}
```

`telemetry()` reports IO starvation, H2D credit stalls, compute starvation, and occupancy samples. `flush()` waits for in-flight method calls, resets all credits and tickets, and advances a cancellation epoch so bounded waiters return without deadlock.

## Benchmark

`stage_ring_bench` runs 20,000 handoffs for 2, 3, 4, and 8 slots under three IO/H2D/compute latency ratios. It prints mean handoff latency in nanoseconds and effective pipeline utilization as a CSV table. Run it with:

```sh
./build-rel/stage_ring_bench
```

The measured output is intentionally produced on the target machine because scheduler, CPU frequency, and build flags affect the numbers. A Release run in this repository reported the following values.

```text
ratio       slots  mean_handoff_ns  utilization_percent
100:300:600 2      3336             17.36
100:300:600 3      3373             25.97
100:300:600 4      3432             32.86
100:300:600 8      5123             33.58
300:300:300 2      3304             15.80
300:300:300 3      3415             22.99
300:300:300 4      3470             29.63
300:300:300 8      4021             31.23
600:300:100 2      3296             17.53
600:300:100 3      3368             25.93
600:300:100 4      3428             33.28
600:300:100 8      3989             34.61
```
