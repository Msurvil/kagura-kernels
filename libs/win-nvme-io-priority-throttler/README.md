# win-nvme-io-priority-throttler

A standalone MIT C++20 library for protecting foreground reads during background
prefetch. The controller decides which bytes may be submitted. Your application
owns the file handles, issues I/O and reports completions. No external libraries
or device access are required for the tests or benchmark.

## Admission

Link `nvme::io_priority_throttler` after adding this directory to CMake.
Use one controller per shared device and a common monotonic microsecond clock.

```cpp
#include <nvme/io_priority_throttler.hpp>

int main() {
    nvme::ThrottlerConfig config;
    config.p99_watermark_us = 500;
    nvme::IoPriorityThrottler io(config);

    // Example timeline with two overlapping requests.
    auto prefetch = io.try_acquire_background_up_to(256 * 1024, 0);
    auto read = io.try_acquire(nvme::Priority::foreground, 4096, 10);
    if (read) {
        read.complete(130);  // 120 us foreground latency
    }
    if (prefetch) {
        // The submitted length must match prefetch.bytes().
        prefetch.complete(280);
    }
}
```

- `try_acquire` reserves the entire request or returns an empty permit. Retry
  after completions or token refill. For large prefetches, use
  `try_acquire_background_up_to` and advance by the granted length. Use exact
  admission for aligned reads and size them to fit the floor.
- Keep the move-only permit until the I/O finishes. Completion releases the
  reservation once. Cancellation or destruction releases it without a latency
  sample. Spent rate tokens stay spent. The controller is thread-safe and must
  outlive all permits. Give each permit a single owner.
- For reads outside the controller, call `report_foreground_latency(us)` once
  per completion. Foreground permits already report latency on `complete`.
- `pause_background()` blocks all new background admissions, including the
  floor. Existing requests drain normally. `resume_background()` reopens
  admission. The calls are idempotent.

## Limits and feedback

Each priority has an independent, initially full token bucket. Set
`{bytes_per_second, burst_bytes}` in `ThrottlerConfig`. Foreground defaults to
unlimited `{0, 0}`. Background defaults to 2 GiB/s with a 4 MiB burst. Integer
refill retains fractional credit up to the burst limit and ignores stale ticks.
Admission, completion, feedback and snapshots allocate no heap memory.

The background byte target starts at `max_bg_inflight_bytes` (4 MiB). Every
`samples_per_window` foreground completions (default 100, range 1–1024), the
controller computes the exact nearest-rank P99. Above `p99_watermark_us` it
halves the target, bounded below by `min_bg_floor_bytes` (64 KiB). Otherwise it
adds `additive_increase_bytes` (64 KiB) up to the maximum. The watermark is a
feedback threshold and can be exceeded. Without new samples the target holds.

`stats().bg_target_bytes` gates new requests immediately. If a cut leaves
more bytes outstanding than the target, new admissions wait for them to drain.
The effective cap follows the outstanding bytes down to the target. At all times
`bg_inflight_bytes <= bg_cap_bytes <= max_bg_inflight_bytes` and
`bg_qd <= max_bg_qd` (default 32). The positive background rate refills even
under sustained foreground pressure. The floor must fit the burst and the byte
maximum. Invalid settings throw `std::invalid_argument` at construction.

## File priority

On Windows, call `nvme::set_file_priority(handle, priority)` once on each
separate file handle. It requests `IoPriorityHintLow` for background and
`IoPriorityHintNormal` for foreground via `FileIoPriorityHintInfo`. Check
`HintResult` for `applied`, `unsupported`, `invalid_handle` or `failed`.
Software admission works independently of hint support. POSIX accepts a file
descriptor and reports unsupported for valid descriptors.

For portable dispatch, `nvme::SimulatedPriorityScheduler<T, Capacity>` in
`<nvme/simulated_priority_scheduler.hpp>` provides two fixed FIFO queues.
One dispatcher calls `try_push` and `pop`. With both queues ready, a background
request gets a turn after at most eight foreground dispatches by default.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. The commands below use the workspace
build wrapper. Omit the `oss-build-slot` prefix on standalone systems.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release --output-on-failure -j1
./build-rel/throttler_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNVME_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option enables ASan and UBSan with GCC or Clang. With a
multi-configuration Windows generator run `build-rel/Release/throttler_bench.exe`.
Set `BUILD_TESTING=OFF` and `NVME_BUILD_BENCHMARK=OFF` for a library-only build.

## Release benchmark

These are **simulated device measurements** from the Linux Release run. Both
runs use seed 12345, a 32-slot FIFO device, 192 µs parallel setup and serialized
transfers of 16 µs per 4 KiB read or 64 µs per 64 KiB prefetch. Bursts of 8–16
reads arrive every 2 ms against a continuous prefetch backlog. Only the
throttled run applies admission control, with a 2 MiB maximum and other defaults.
After 200 ms of warmup, four simulated seconds covered 24,027 foreground reads.

| Metric | Unthrottled | Throttled | Reduction |
| --- | ---: | ---: | ---: |
| Foreground p50 | 1,952 µs | 336 µs | 82.79% |
| Foreground p95 | 2,272 µs | 480 µs | 78.87% |
| Foreground p99 | 2,320 µs | 528 µs | 77.24% |
| Background MB/s | 925.60 | 703.17 | 24.03% |

Latency includes queueing from arrival through completion. Throughput counts
completed prefetch bytes in decimal MB/s. Physical devices and drivers may
show different tradeoffs.
