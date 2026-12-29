# perf-round-waterfall-model

A standalone MIT C++20 library for projecting decode/verify throughput from measured stage times. It uses only the standard library. No GPU or device runtime is required.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. These commands use the workspace's build wrapper. On other machines omit `oss-build-slot`. With a multi-configuration generator, select the configuration with `--config Release` and `ctest -C Release`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/waterfall_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DWATERFALL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Link `waterfall::waterfall` after `add_subdirectory`. Set `BUILD_TESTING=OFF` and `WATERFALL_BENCHMARK=OFF` for just the library. The sanitizer option supports GCC and Clang.

## Project a round

```cpp
#include "waterfall/export.hpp"
#include <iostream>

int main() {
    using namespace waterfall;
    // HBM, DDR5, PCIe, NVMe in decimal GB/s, compute in TFLOP/s.
    Round round({1200, 80, 32, 10, 120}, 4.0);
    auto cpu = round.add({Lane::CpuMoE, 5.0, {.ddr5_bytes = 240e6}});
    auto copy = round.add({Lane::PcieH2D, 2.0, {.pcie_bytes = 32e6}}, {cpu});
    round.add({Lane::GpuCompute, 1.0, {.flops = 90e9}}, {cpu, copy});

    const Change overlap[]{RemoveEdge{cpu, copy}};
    const Change faster[]{ScaleLane{Lane::PcieH2D, 0.5}};
    const Wave waves[]{{"Overlap", overlap}, {"Faster link", faster}};
    std::array<Row, 3> rows;
    std::array<Tornado, 3> ranks;
    WaterfallProjector p(round);
    p.project(waves, rows, ranks);
    std::cout << to_markdown(rows);
}
```

The baseline takes 8 ms. Overlap reduces it to 6 ms. Halving the copy time saves **0 ms** because the GPU still waits for 5 ms of CPU work. The final projection is 666.667 tok/s.

## Reading the model

- Each round has up to 64 stages. Use explicit dependencies for resource serialization, even within a lane. Split streaming transfers into blocks with separate readiness edges. Each stage starts at the latest finish of its predecessors, or zero for a source. The latest sink finish gives `round_ms`. Throughput is `1000 * tokens_per_round / round_ms`, allowing fractional mean accepted tokens.
- `evaluate(round)` returns each stage's start, finish, slack, critical path membership, limiting resource and % SOL. All zero-slack stages are critical. The selected longest path breaks ties by lowest sink and predecessor IDs. The bottleneck is the lane contributing the most time along that path, with ties in enum order.
- The ideal stage duration in ms is the maximum of the four `bytes / (GB/s * 1e6)` terms and `FLOPs / (TFLOP/s * 1e9)`. The round lower bound is the larger of the longest path using ideal durations and the largest total demand on any one resource. The latter accounts for bandwidth shared by parallel paths. The timeline itself does not simulate contention.
- % SOL is `100 * lower_bound / elapsed`. A stage without counters contributes zero ideal time and reports 0% SOL. Values above 100% expose inconsistent counters, peaks or assumed overlap. A wave can improve throughput and reduce % SOL when it lowers the ideal time too.
- `ScaleStage` and `ScaleLane` multiply time and optionally all work counters. `SetHardware` preserves stage efficiency by scaling time by the new-to-old ideal duration ratio. Unmetered stages keep their times. Edited stages are clamped to their final ideal durations once per wave. Use `AddEdge` and `RemoveEdge` to change overlap.
- `apply` rejects invalid graphs and slower rounds without committing the wave. `project` retains earlier successful waves. Durations and counters must be finite and nonnegative. Peaks, tokens, total elapsed time and durations with nonzero work must be positive. Zero-time barriers are valid.
- `tornado(fraction)` perturbs one lane at a time, defaulting to ±10% of duration. Savings respect stage floors. Rankings use savings plus slowdown cost, breaking ties in lane order. Pass a rankings buffer to `project` for every step or omit it to skip sensitivity analysis.
- Evaluation, projection and ranking use fixed storage and allocate no heap memory on success. Keep change arrays alive during projection and wave names alive while using rows. `to_csv` and `to_markdown` return strings with locale-independent three-decimal values and LF row endings. Deltas are relative to the preceding row. SOL changes are percentage points.

## Benchmark

`bench/waterfall_bench.cpp` models a synthetic nine-stage round with four accepted tokens. It prints a five-wave waterfall, then runs 50,000 sweeps with independent uniform ±10% stage-time variation and seed `20261229`. Each timed sweep constructs the graph, applies five waves and evaluates the final six-lane tornado. Printing and sorting are outside the timed loop.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread. The simulator ran **177,819 sweeps/s** with 5.624 µs mean wall time per sweep. Individual simulation calls took 5.500 µs at p50 and 5.590 µs at p95. Host timings vary with load.

| Synthetic scenario | ms/round | tok/s | % SOL | Bottleneck |
|:---|---:|---:|---:|:---|
| Baseline | 12.100 | 330.579 | 71.901 | GpuCompute |
| Dual-lane I/O overlap | 8.700 | 459.770 | 71.264 | StorageRead |
| Sub-block H2D streaming | 8.200 | 487.805 | 63.415 | CpuMoE |
| CPU VNNI 2-row kernel | 7.400 | 540.541 | 70.270 | StorageRead |
| Graph island fusion | 7.040 | 568.182 | 73.864 | StorageRead |
| Mixed-precision VRAM core | 6.270 | 637.959 | 71.451 | StorageRead |

Across the sweeps, final projected throughput averaged 637.877 tok/s with p05–p95 of 611.295–666.203 tok/s. In the nominal final round, reducing storage time by 10% saves 0.290 ms. The same reduction in CPU time saves nothing.
