# win-nvme-request-telemetry

A standalone MIT C++20 library for measuring the lifecycle of NVMe requests. The application supplies the five event callbacks. Capture needs no device access, drivers, or external libraries.

## Capture

Link `nvme_telemetry::nvme_telemetry` after adding this directory with `add_subdirectory`. This example simulates a request with a deterministic clock. In production, use `MonotonicClock clock;` and call each stamp at the corresponding event.

```cpp
#include <nvme_telemetry/telemetry.hpp>
#include <iostream>

int main() {
    using namespace nvme_telemetry;
    IoTelemetryRing ring(4096);
    MockClock clock(0, 10);
    IoRequestRecord r{};
    r.request_id = 42;
    r.lane = 1;
    r.layer = 8;
    r.bytes = 8192;
    r.subblocks = 2;

    if (!r.stamp(Stage::enqueue, clock) ||
        !r.stamp(Stage::submit, clock) ||
        !r.stamp(Stage::first_subblock_done, clock) ||
        !r.stamp(Stage::last_subblock_done, clock) ||
        !r.stamp(Stage::h2d_ready, clock)) return 1;
    if (!ring.try_push(r)) return 2;

    const auto records = ring.drain();
    std::cout << summary_json(analyze(records));
}
```

`MonotonicClock` reads `CLOCK_MONOTONIC_RAW` on Linux and `QueryPerformanceCounter` on Windows. Readings are unsigned nanoseconds in a local clock domain. Hardware resolution can be coarser than 1 ns. Use one clock domain per trace. `stamp_at(stage, ns)` accepts timestamps captured elsewhere.

Give each 64-byte, 64-byte-aligned record one writer at a time. Set a positive subblock count. Stamps accept equal times, including zero, and reject skipped, repeated or backwards stages without modifying the record. For a single subblock, pass the same completion time to both completion stages. Bits 0–4 of `flags` mark the captured stages. Set `IoRequestRecord::failed` or `IoRequestRecord::cancelled` with `|=` to retain an unsuccessful request. Higher bits are available to the application.

## Ring semantics

Construction allocates a fixed array of records and one 64-bit atomic tag per slot. Capacity must be positive. Stamping, publication and histogram updates allocate nothing. Publication requires lock-free 64-bit atomics and supports multiple producers.

- Each `try_push` reserves a ticket and makes one attempt at its circular slot. The default `OverflowPolicy::overwrite_oldest` replaces a published record and increments `overwritten()`. With `drop_newest`, the existing record stays.
- A busy slot, a stale ticket, a lost slot claim or a rejected replacement returns `false` and increments `dropped()`. Producers never wait or search other slots. Use a new ring after 2⁶² − 1 attempts.
- `snapshot()` copies published records in ticket order. `drain()` also frees copied slots. Both allocate and can run concurrently with producers. A scan can miss an in-flight or replaced record. Stop producers before a final drain for a consistent batch.

## Analysis and export

`analyze` counts incomplete, unsuccessful and malformed records in `excluded`. For each accepted request, `stage_deltas` returns these nanosecond differences in `stage_names` order.

| Metric | Difference |
| --- | --- |
| `queue_wait` | submit − enqueue |
| `ttfb_io` | first subblock done − submit |
| `io_tail` | last subblock done − first subblock done |
| `h2d_stage` | H2D ready − last subblock done |
| `end_to_end` | H2D ready − enqueue |

The batch analyzer sorts raw samples for exact nearest-rank p50, p90, p99 and p99.9. Means use a two-word integer sum and a floating-point division. For online estimates, call `LatencyHistogram::add` per sample with one histogram per metric and writer. Each uses 7,424 counters, exact through 255 ns and 128 buckets per doubling thereafter. `percentile(999)` estimates p99.9 using the bucket upper bound capped at the observed maximum. Relative error is below 1/128 for positive values.

- `effective_gbps` is total accepted bytes divided by the time from earliest enqueue to latest H2D ready in ns, giving decimal GB/s.
- `busy_ns` is the union length of all accepted request intervals. `overlap_efficiency` is the fraction of summed end-to-end time hidden by concurrency, computed as `(sum_ns − busy_ns) / sum_ns`. Idle gaps reduce throughput without increasing overlap. Empty statistics and zero-denominator ratios return zero.

`summary_csv` and `summary_json` use a fixed field order, locale-independent numbers and LF endings. `dump_trace` and `load_trace` work on bytes. `save_trace` and `load_trace_file` work on paths. Version 1 has a 24-byte little-endian header (eight-byte `NVMTRACE` magic, 16-bit version and header size, 32-bit stride, 64-bit count), 64-byte records in field order and a trailing CRC-32 of the header and payload. Invalid headers, lengths and checksums throw `std::invalid_argument` before decoding. File I/O failures throw `std::ios_base::failure`.

## Build and verify

Use CMake 3.21+ with a C++20 compiler. The commands below use the repository's build-slot wrapper. Outside this workspace, omit the `oss-build-slot` prefix. For multi-configuration Windows generators, build with `--config Release` and test with `-C Release`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/telemetry_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTELEMETRY_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

## Measured Release performance

Linux x86-64, Ryzen 7 5800X, four visible CPUs, GCC 13.3. Single-producer results are medians of nine runs of 250,000 iterations after one warm-up, with a 4,096-slot overwriting ring.

| Measurement | Result |
| --- | ---: |
| Clock read with monotonicity check | 22.68 ns |
| Publish a prepared record | 6.86 ns |
| Five stamps and one publication | 119.35 ns/request |
| Amortized cost per lifecycle event | 23.87 ns |
| Four producers, 262,144 verified requests | 11.400 million requests/s |

The benchmark checks a 30 ns single-producer budget for the clock read, publication and amortized event cost. Both timed paths counted zero C++ heap allocations, including aligned allocations. The four-producer run sized the ring for the entire batch and saw zero drops or overwrites. These timings measure telemetry overhead and depend on the host clock and load.
