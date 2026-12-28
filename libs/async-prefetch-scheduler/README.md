# async-prefetch-scheduler

A standalone C++20 library for predicting and scheduling the next layer's mixture-of-experts (MoE) weights. It includes a cycle-based simulator and a synthetic router. The library uses only the standard library and is [MIT licensed](LICENSE).

## Build and test

Use CMake 3.20+ with a C++20 compiler. The commands below use a single-configuration generator.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DAPS_WARNINGS_AS_ERRORS=ON
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_prefetch_sched

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DAPS_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

GCC and Clang support the combined sanitizer option. With Visual Studio, use `--config Release` for the build and `-C Release` for CTest. To embed the library, use `add_subdirectory(async-prefetch-scheduler)` and link `aps::scheduler`.

## Replay a trace

```cpp
#include <aps/simulator.hpp>
#include <iostream>

int main() {
    const aps::Shape shape{32, 64, 8}; // layers, experts per layer, top-k
    const auto trace = aps::make_trace(shape, 512);
    aps::MarkovTransitionPredictor predictor(shape);
    aps::SimulationConfig cfg;
    cfg.queue_latency_cycles = 12'000;
    cfg.compute_cycles = 350'000;
    const auto result = aps::simulate(trace, cfg, &predictor);
    std::cout << result.effective_tok_s << " tok/s, " << result.speedup << "x\n";
}
```

Each run resets the predictor. Omit it for demand-only or pass a fourth argument pointing to an `aps::ResidentSet` for a fixed cache. To replay your own data, fill `Trace::routes` in token, layer, top-k order with distinct zero-based IDs per route.

## Scheduling live transfers

The caller owns the I/O and weight buffers. Serialize scheduler calls and completion callbacks. Both banks hold `prefetch_budget_slots` slots each (0 through the expert count). Normal predictor and scheduler operations allocate no memory after construction.

1. Call `begin_layer(layer, actual, resident)` in layer order starting at zero. Stop cancelled writes before their slots are reused. Fetch demand IDs and wait for pending pins. Report transfer completions via `complete(ticket)`. Duplicate and stale completions return false.
2. Call `observe` with the actual route, then `predict` into caller-owned storage. During compute, pass the ranked IDs to `plan` and issue its tickets into the opposite bank. Repeated calls skip resident and previously issued keys. Copy tickets needed beyond the next plan call.
3. Call `end_layer()` after compute to release pins and swap banks. It rejects unfinished pins. The final layer issues nothing, so each token starts with a demand lookup.

Implement `aps::Predictor` for a custom ranking. Markov tracks up to 16 targets by default per source expert per layer transition using bounded heavy-hitter counters. It sums conditional frequencies and halves saturated rows. Momentum retains 7/8 of each expert's heat per layer visit. Oracle uses the true next route under the same budget. Only strategies requesting lookahead receive future data.

## Timing and metrics

The simulator uses one FIFO link with overlapping request latencies and serialized payloads. A transfer takes `ceil(bytes_per_expert * clock_hz / bandwidth_bytes_per_second)` cycles. Set `layer_compute_cycles` for nonuniform layer times. Arithmetic that exceeds the 64-bit timing range throws.

At a layer boundary, wrong requests cancel immediately, useful transfers keep their progress, and new demand requests enter the queue. The model assumes preemptible I/O and excludes scheduler CPU time. Real devices can have additional cancellation and contention costs.

- `prefetch_hit_rate` counts ready prefetches divided by all nonresident requests, including layer zero.
- `useful_bytes_ratio` divides bytes of consumed prefetches, including late arrivals, by all transferred prefetch bytes. `wasted_io_bytes` includes only bytes already sent before cancellation. Empty ratios are zero.
- `total_stall_ms` sums time waiting for weights. `effective_tok_s` includes compute and stalls. Speedup divides demand-only cycles by simulated cycles with the same cache and trace.

## Benchmark sample

GCC 13.3, Linux, Release `-O3`. The matrix runs 512 tokens per case with seed 42, Zipf exponent 1.1, 65% layer transitions, 15% temporal repeats, top-8 routing, eight slots per bank, 1 MiB experts and an empty cache. It covers 4, 16 and 32 GB/s at a simulated 1 GHz.

Simulated results for 64 experts, 32 layers, 16 GB/s, 12 µs latency and 350 µs compute per layer follow.

| Strategy | Ready hit | Useful bytes | Wasted MiB | Stall ms | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Demand | 0% | 0% | 0 | 8786.5 | 35.26 | 1.000× |
| Markov | 36.95% | 69.97% | 31856.1 | 5350.3 | 46.19 | 1.310× |
| Momentum | 31.00% | 57.36% | 40274.6 | 5947.9 | 43.83 | 1.243× |
| Oracle | 60.55% | 100% | 0 | 3231.3 | 57.11 | 1.620× |

Host timing for `plan()` was 65.5, 66.1 and 66.2 ns/layer for 64/32, 128/48 and 256/64 experts/layers respectively. These are medians of nine passes timed in batches of 128 schedulers with eight uncached candidates. Prediction, completion and release are outside the timed interval. Host timings vary by machine.
