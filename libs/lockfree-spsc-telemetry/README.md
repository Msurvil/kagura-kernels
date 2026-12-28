# lockfree-spsc-telemetry

Header-only C++20 telemetry under the [MIT license](LICENSE). The only
requirements are the standard library, threads, and lock-free atomics for
`size_t` and `uint64_t`. Include `include/` directly or use
`add_subdirectory` and link the CMake target `lockfree-spsc-telemetry`.

```cpp
#include <lockfree_spsc_telemetry/telemetry_collector.hpp>
#include <array>
#include <iostream>

int main() {
    telemetry::SpscEventRing<telemetry::TelemetryEvent> ring(4096);
    std::array<telemetry::HdrHistogram, 2> metrics{};
    {
        telemetry::TelemetryCollector collector(ring, metrics);
        (void)ring.try_emit({0, 12500});  // metric ID, latency in ns
        (void)ring.try_emit({1, 840});
        collector.flush();
        std::cout << collector.snapshot(0).to_json() << '\n';
    } // final drain and join
    std::cout << metrics[1].to_text() << " dropped=" << ring.dropped() << '\n';
}
```

## Concurrency and storage

- Give each ring one producer and one consumer. All slots of a nonzero
  power-of-two capacity are usable. Events must be default constructible,
  trivially copyable and trivially copy assignable. The ring allocates once.
- `try_emit` returns false and increments `dropped()` on each full-ring attempt.
  The producer never waits. `try_drain_batch(std::span<T>)` returns the FIFO
  count copied. The cursors use 64-byte alignment, cached remote positions
  and acquire/release publication.
- While the collector runs, use `snapshot(id)` for synchronized reads. It owns
  the consumer role and polls every 100 µs when idle. `flush()` waits for
  prior events. `rejected()` counts invalid IDs and saturated histograms.
  Finish producing before owner-only `stop()` or destruction. Keep the ring
  and histograms alive through shutdown.

## Histogram accuracy

`HdrHistogram(lowest_value, highest_value, significant_digits)` defaults to
1 ns through 60 s and 3 digits. It allocates a fixed array once. Supply the
array as the first argument to avoid that allocation entirely.

```cpp
using H = telemetry::HdrHistogram;
std::array<std::uint64_t, H::required_buckets(1, 1'000'000, 2)> storage;
H latency(storage, 1, 1'000'000, 2);
```

| Digits | Bins per doubling S | Maximum relative error | Bucket bytes for 1 ns to 60 s |
|---:|---:|---:|---:|
| 1 | 64 | 0.78125% | 15,736 |
| 2 | 512 | 0.09765625% | 113,648 |
| 3 | 1,024 | 0.048828125% | 219,104 |

`quantile(q)` uses nearest rank for q in [0, 1]. The p50, p90, p95, p99 and
p99.9 ranks use exact integer arithmetic, even above 2⁵³ samples. Integer
values below 2S are exact. Wider bins report their midpoint bounded by the
observed extrema. Each bin of width W > 1 starts at or above S × W, so the
relative error is at most 1/(2S). The original values within a bin cannot
in general be recovered. The first and last ranks return exact extrema.

`record` clamps unsigned values to the inclusive range and counts each
direction separately. All statistics describe the clamped samples. Empty
statistics return zero. The mean uses a two-word integer sum and returns a
double. Recording takes O(1) time using a bit scan. Queries and merges take
at most one scan per quantile or merge. A count overflow or incompatible
merge returns false with no changes. JSON and text formatting allocate
strings outside the recording path.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j2
ctest --test-dir build-release -C Release -j2 --output-on-failure
./build-release/bench_telemetry

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DTELEMETRY_SANITIZERS=ON -DTELEMETRY_BENCHMARK=OFF
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j2 --output-on-failure
```

Use GCC or Clang for combined ASan and UBSan. With Visual Studio, the
Release benchmark is `build-release/Release/bench_telemetry.exe`.

## Measured performance

GCC 13.3, Linux x86-64 VM, Ryzen 7 5800X, `-O3 -DNDEBUG`. Medians of seven
runs after warmup, 8,388,608 events per run, 16-byte events and default
histograms. Timing depends on CPU placement and scheduling.

| Operation | Result |
|---|---:|
| Single-thread `record` | 2.23 ns/op |
| Uncontended `try_emit`, drain excluded | 0.95 ns/op |
| Producer and checksum consumer | 492.11 M events/s |
| Producer and histogram collector | 271.48 M events/s |

Latency is elapsed time per operation over repeated calls. The throughput
runs use a 16,384-slot ring, batches of up to 256 and retries on overflow.
They include the final drain and thread join.
