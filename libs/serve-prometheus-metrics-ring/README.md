# serve-prometheus-metrics-ring

A standalone MIT C++20 library for inference telemetry. It uses only the standard library and requires lock-free 64-bit integer and double atomics. Link the CMake target `prom_metrics::prom_metrics` after adding this directory with `add_subdirectory`.

## Serving example

```cpp
#include <prom_metrics/inference.hpp>

int main() {
    using namespace std::chrono_literals;
    prom_metrics::Registry registry;
    prom_metrics::InferenceMetrics metrics(registry, {{"model", "decoder"}}, 8192, 10s);

    metrics.requests.inc();
    metrics.active_requests.add(1);
    metrics.queue_depth.set(3);
    metrics.kv_hit_ratio.set(0.875);
    metrics.vram_bytes.set(8589934592.0);
    metrics.ttft.observe(42ms);
    metrics.tpot.observe(1350us);
    metrics.active_requests.add(-1);

    std::string body;
    registry.render_prometheus(body);
    const auto recent = metrics.ttft.recent.summary();
    return recent.complete && !body.empty() ? 0 : 1;
}
```

Register all series on one thread before starting workers. The registry owns the metrics and must outlive their handles. Keep the preset alive for its local rings. Workers can update shared handles while multiple scrapers render into separate strings. Rendering replaces the buffer and reuses its capacity.

The preset exports `llm_requests_total`, `llm_active_requests`, `llm_queue_depth`, `llm_kv_hit_ratio` (0 to 1), `llm_vram_bytes`, `llm_ttft_seconds` (time to first token) and `llm_tpot_seconds` (time per output token). Pass nonnegative microseconds or coarser integral durations. Each latency observation updates a lifetime histogram and a local ring.

## Custom metrics and guarantees

- `add_counter(name, help, labels)` accepts a base name or a name ending in `_total`. `add_gauge` has the same arguments. Gauges support `set` and `add`.
- `add_histogram("wait_seconds", "Queue wait.", {100, 500, 1000}, {}, prom_metrics::Scale::micro)` takes strictly increasing inclusive bounds. An empty list gives only `+Inf`. Integer ticks keep sums exact. The scale divides bounds and sums by 1, 1,000, 1,000,000 or 1,000,000,000 for `units` (default), `milli`, `micro` or `nano`.
- Updates use cache-line-aligned atomics without heap allocation or mutexes. Counter increments and histogram observations return false on negative input or unsigned 64-bit overflow. Each observation touches at most one finite bin. Scrapes accumulate bins and use one count for `+Inf` and `_count`. During writes fields can reflect different instants. Totals are exact once writers finish.
- Use ASCII metric names, UTF-8 help and label values, unique label names and consistent keys, help and bounds per family. Invalid registrations, reserved names and duplicate series throw `std::invalid_argument`. Family and series order is deterministic. The default is Prometheus text 0.0.4. Pass `prom_metrics::Format::open_metrics` as the second render argument for OpenMetrics 1.0 counter headers and a final `# EOF` line.

## Local dashboards

`RecentRing(capacity, window)` retains up to `capacity` observations. A summary selects timestamps in `(now - window, now]` at millisecond resolution using a steady clock. It returns the retained count, observations per second over the full window, and nearest-rank P50, P90, P95 and P99 in input ticks (microseconds for the preset). Empty percentiles are zero. Reads copy and sort samples on the dashboard thread.

Size the ring for peak rate times window duration. If samples expire from storage early or a writer races a read, `complete` can be false. Treat the rate as a lower bound and percentiles as estimates in that case. Ring coverage never resets or reduces exported totals.

## Build and verify

Use CMake 3.20 or newer. The commands include the workspace scheduling wrapper `oss-build-slot`. Omit that prefix on a standalone installation. With a multi-configuration generator select Release using `--config Release` and `ctest -C Release`. The combined sanitizer option targets GCC and Clang on Linux.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/prom_metrics_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPROM_METRICS_SANITIZE=ON -DPROM_METRICS_BENCHMARK=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The ten tests include an independent parser, malformed text, allocation instrumentation, deterministic reference calculations and live scrapes during 8 × 100,000 writes. The concurrency test requires an exact count of 800,000 and a sum of 3,600,000.

## Release benchmark

Measured on Linux x86-64 with GCC 13.3 and four visible logical CPUs. Each result is the median of seven timed rounds after warm-up.

| Operation | Mean time per worker, median round | Aggregate throughput |
| --- | ---: | ---: |
| Histogram observe, 1 thread | 5.91 ns/op | 169.23 million/s |
| Histogram observe, 8 threads | 412.45 ns/op | 15.94 million/s |

Each worker replays 100,000 observations against the same TTFT histogram with 11 finite bounds. The benchmark checks the final sum and count. Times include contention and scheduling, with eight workers sharing four CPUs. Throughput uses the elapsed time from first start to last finish.

A full **2,842-byte Prometheus scrape took 1.46 µs** per render for seven labeled families, including two histograms. Each round renders 10,000 times into a reused string. Dashboard sorting and network I/O are outside the measurement.
