# benchmark-telemetry-ring-sink

MIT-licensed C++20 inference telemetry with a lock-free single-producer, single-consumer ring, per-stage HDR-style histograms, asynchronous JSON snapshots, and Before/After regression reports. Uses only the standard library and platform threads.

## Build and verify

Use CMake 3.20+ and a C++20 compiler with always-lock-free 64-bit and boolean atomics. The sanitizer option uses GCC or Clang.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_telemetry_ring

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DTELEMETRY_SANITIZERS=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

The benchmark times batches of `AsyncSink::record` calls with a live consumer. It warms up once, then reports the median, minimum and maximum of 11 bursts of 1,048,576 events. Each burst fits in the ring even if the worker falls behind. It checks counts and drops after each run. The **<15 ns/record** target covers enqueueing a supplied duration. Caller timing, setup, final drain and file writes are outside the timed interval. Results depend on the machine and scheduler.

## Collect

Link the CMake target `telemetry`. Use one sink per producer. Pass elapsed nanoseconds, measured by the caller.

```cpp
#include <telemetry/sink.hpp>
#include <span>

telemetry::Snapshot collect(std::span<const std::uint64_t> durations_ns) {
    telemetry::SinkOptions options{"after.json"};
    options.capacity = 65'536;
    options.interval = std::chrono::milliseconds{500};
    telemetry::AsyncSink sink(options);

    for (const auto elapsed_ns : durations_ns) {
        (void)sink.record(telemetry::stage::d2h, elapsed_ns);
    }
    return sink.stop();  // Copy the final snapshot, including drops.
}
```

- Stage IDs 0–4 map to `d2h`, `nvme`, `cpu_moe`, `engram` and `h2d`. Other `uint32_t` IDs appear as `stage_<id>`. Use a stable, bounded set of IDs.
- The ring preallocates a positive power of two slots. Its 64-byte-aligned cursors use release publication and acquire refresh. The producer takes no locks, allocates nothing and never waits. A full ring rejects the newest event, increments `dropped()` and returns `false`.
- The worker aggregates accepted events and replaces the output file with cumulative snapshots via rename. Use a writable existing parent directory and one writer per file. Size the ring for bursts during worker sleep and disk I/O.
- Finish producing before calling `stop()`. It drains the ring, publishes the final snapshot and rethrows worker errors. Its reference remains valid until sink destruction. Destruction also joins the worker, but cannot report errors. Calls to `record` after stop return `false`.

## Histograms and snapshots

Samples clamp to 1 ns through 60 s. O(1) insertion retains the top eight bits, with exact buckets through 255 ns and 128 sub-buckets per doubling thereafter. Each active stage uses about 30 KiB of counters. Nearest-rank queries report the integer bucket midpoint, with under 0.4% relative error against the clamped samples. Empty histograms return zero.

The `telemetry/v1` JSON contains `dropped` and a `stages` array. Each stage includes its ID, name, count, `quantiles_ns` (P50/P90/P95/P99/P99.9) and sparse `[lower_ns, count]` buckets. `load_snapshot` validates the generated schema and summaries. Combine independent producers or rounds with `Snapshot::merge` and persist with `save_snapshot`. Counts add exactly, so merging successive cumulative snapshots of the same run would double-count samples.

## Compare runs

Set `options.baseline` to a previous snapshot before constructing the sink. Shutdown automatically writes `<output>.diff.md` and `<output>.diff.json`. Alternatively, compare two saved runs with the CLI. The example simulates an NVMe slowdown when given a baseline.

```sh
cd build-release
./telemetry_example before.json
./telemetry_example after.json before.json
./telemetry_diff before.json after.json --threshold 5 --markdown report.md --json report.json
```

The CLI prints Markdown and exits **0** for a pass, **1** for a regression (expected above), or **2** for invalid input or I/O failure. Any percentile increase strictly greater than `threshold_pct` (default 5%) flags the stage. Equality passes. Added, removed and empty stages have null deltas and do not fail the comparison. Check sample and drop counts alongside the verdict.
