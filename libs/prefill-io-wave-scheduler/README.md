# prefill-io-wave-scheduler

A standalone C++20 library for planning expert reads during mixture-of-experts
prefill. Run VRAM work immediately while RAM copies and cold NVMe reads start
in parallel. The library produces a dispatch plan and a deterministic timeline.
The caller owns device operations, memory and synchronization. [MIT license](LICENSE).

## Use

Add this directory with CMake's `add_subdirectory` and link
`prefill_io::prefill_io`. The library uses only the C++ standard library.

```cpp
#include <prefill_io/timeline.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace prefill_io;
    constexpr std::uint64_t MiB = 1024 * 1024;
    // Each row gives token count, bytes, VRAM presence and RAM presence.
    const std::array<Expert, 4> layer{{
        {8, 8 * MiB}, {32, 8 * MiB, true}, {16, 4 * MiB, false, true}, {64, 4 * MiB}
    }};
    WaveScheduler plan(layer.size());
    TimelineEvaluator sim(layer.size());
    if (plan.plan(layer, {12 * MiB, 2}) != Status::Ok) return 1;
    // Compute ns/token, read and H2D bytes/us, then both startup costs in ns.
    constexpr Timing timing{15'000, 1750, 24'000, 45'000, 4'000};
    for (auto policy : {Policy::Sequential, Policy::Waves}) {
        if (sim.evaluate(plan, timing, policy) != Status::Ok) return 1;
        const auto m = sim.metrics();
        std::cout << m.makespan_ms() << " ms, " << m.gpu_idle_percent()
                  << "% GPU idle, " << m.peak_staging_bytes << " staging bytes\n";
    }
}
```

Construct each workspace once for the maximum layer length, including inactive
IDs. Planning and evaluation allocate no heap memory. Each successful plan owns
a snapshot. Views last until the next call on their owner. Errors return a
`Status` and clear the corresponding output. Use separate workspaces for
concurrent calls.

## Dispatch contract

* The array index is the expert ID. Zero tokens skip the expert. Active experts
  need positive byte counts. VRAM takes precedence over RAM when both flags are set.
* `compute_order()` concatenates `vram_order()`, `ram_order()` and `cold_order()`.
  The first two follow ID order. Cold experts use descending tokens per byte,
  an estimate of compute time per unit of I/O. Exact integer comparisons break
  ties by lower ID. The example runs IDs 1, 2, 3, 0.
* Submit each `waves()` entry's `cold_order().subspan(first, count)` in order
  once the first `after_copies` cold H2D copies have completed. Before each
  read wait for a free slot under `max_qd`. Refill on any read completion,
  even when earlier requests are still running.
* Copy RAM experts first, then cold experts in read submission order. Reserve
  each cold payload from read submission through H2D completion. The planner
  advances the required copy prefix just enough to keep the live byte sum
  within `max_staging_bytes`. Existing RAM buffers use no additional staging.
  Cold work requires positive depth and enough space for the largest cold expert.

Planning takes O(E + C log C) time for E layer entries and C active cold experts.
Each workspace uses O(E) space at its configured capacity.

## Timeline

`Sequential` completes all stages of each active ID before starting the next.
`IdPrefetch` overlaps the stages in ID order. `Waves` uses the dispatch plan.
The model has one compute stream, one H2D stream and independent read slots.
Read bandwidth is **per request**. Each transfer takes its fixed latency plus
the transfer time rounded up to a whole nanosecond. Rates must be positive.
Unrepresentable timestamps return `TimeOverflow`.

`timeline()[id]` exposes half-open intervals. Completions release resources
before submissions at the same timestamp. GPU idle percentage counts all time
outside compute, including startup. Empty layers report zero for every metric.

## Build and verify

Use CMake 3.21 or later. The commands below use this workspace's build slot
wrapper. Omit `oss-build-slot` on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/io_wave_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPREFILL_IO_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option targets Linux GCC and Clang. For MSVC multi-configuration
builds, use `--config Release` when building and `-C Release` when testing.

## Benchmark

`io_wave_bench` routes each token to four distinct experts across 32 seeded
layers of 128 experts. Half the candidate draws target the last 32 IDs. Each
layer has 32 VRAM, 32 RAM and 64 cold experts of 4, 8 or 12 MiB. The model
uses the example timing, 64 MiB of staging and a read depth of four.

Planning latency is the median of nine batches of 4,096 plans. It excludes
routing and simulation. Makespans are simulated means per layer. Speedups
compare total simulated times over identical inputs.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release. The checksum was
`23080320`. Planning throughput ranged from 527,891 to 725,599 layers/s.
Peak cold staging reached 64 MiB at each chunk size.

| Tokens | Plan µs/layer | Serial ms | ID prefetch ms | Waves ms | GPU idle, serial → waves | Serial / waves | ID prefetch / waves |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.378 | 256.20 | 61.39 | 61.19 | 98.50% → 93.72% | 4.19× | 1.00× |
| 128 | 1.706 | 315.81 | 74.11 | 75.03 | 97.57% → 89.76% | 4.21× | 0.99× |
| 256 | 1.883 | 353.59 | 81.49 | 82.92 | 95.66% → 81.48% | 4.26× | 0.98× |
| 512 | 1.894 | 374.07 | 85.33 | 83.87 | 91.79% → 63.37% | 4.46× | 1.02× |
| 1024 | 1.869 | 404.79 | 101.94 | 84.10 | 84.82% → 26.94% | 4.81× | 1.21× |
| 2048 | 1.697 | 466.23 | 140.57 | 122.88 | 73.64% → 0.00% | 3.79× | 1.14× |

At 128 and 256 tokens, ID prefetch finished slightly sooner. Density order
is a heuristic. Its benefit grows when early compute can hide later reads.
At 2048 tokens the simulated GPU stayed busy for the full layer. Actual device
performance depends on bandwidth sharing, routing and compute costs.
