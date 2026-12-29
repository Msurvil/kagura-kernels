# win-nvme-qd-adaptive-splitter

A standalone MIT C++20 library for planning scattered reads on Linux and Windows. It needs only the standard library and native file APIs. Link the CMake target `nvme::splitter`.

## Plan a batch

```cpp
#include "nvme/model.hpp"

int main() {
    using namespace nvme;
    const ReadSpan spans[]{{8192, 2 * sector_bytes}, {17, 100}, {40960, 4 * 1024 * kib}};
    const ReadPlanBuilder builder(sector_bytes);
    AdaptiveQdController controller;
    ReadPlan plan;
    constexpr auto size = 8 * 1024 * kib;

    while (!controller.settled()) {
        if (builder.build(spans, size, controller.next(), plan) != PlanError::none) return 1;
        if (!controller.observe(NvmeModel::measure(plan))) return 2;
    }
    return builder.build(spans, size, controller.best(), plan) == PlanError::none ? 0 : 3;
}
```

- Supply the source size in bytes and up to 32 offset/length pairs. Empty spans retain their index. Invalid settings, an unaligned merge gap, overflow, or reads beyond the source leave an empty plan.
- Logical requests can start or end on any byte. Physical commands round outward to 4 KiB sectors. A request needing a partial final sector fails with `incomplete_sector`. Overlaps and adjacency coalesce. A sector gap up to `merge_gap_bytes` can be bridged when the next useful sector fits in the current command.
- `split_bytes` caps command length at 128, 256, 512 or 1024 KiB. If the queue would be underfilled, the widest eligible run is split one command at a time. Full splits have a 128 KiB floor. Short extents and tails can be smaller, so some batches use fewer slots than requested.
- A plan stores fixed arrays of requests and runs. `command(i)` computes the read on demand. Planning, mapping, controller updates and execution with caller storage require no heap allocation.

## Execute and tune

Submit commands from index zero through `command_count() - 1`, keeping at most `plan.settings().target_qd` in flight. Use a separate sector-aligned buffer per active read. Check `plan.accepts(outputs)` before submitting. Each original span needs its own disjoint writable byte span. Call `plan.scatter(i, completed_data, outputs)` with exactly the command length in any completion order. Only requested bytes are copied. For custom scatter operations, `for_each_mapping` supplies the request index, destination offset, command offset and byte count.

For synchronous execution, include `nvme/reader.hpp` and use `execute(plan, reader, scratch, outputs)` with a 4 KiB aligned scratch buffer of at least `plan.max_command_bytes()`. `FileReader` uses positioned reads on Linux and Windows. `MemoryReader` uses an immutable byte span. Both require separate source, scratch and output storage. An I/O error can leave earlier commands copied.

Use one controller per workload. In a live loop, plan with `next()` and pass the matching batch's decimal GB/s and p99 completion time in microseconds to `observe`. Invalid measurements are rejected. The search compares four split caps, probes QD 8–24 with halving steps, then checks the caps again at the winning depth. A bounded tail-latency penalty and a 1% improvement threshold discourage churn.

Once settled, `best()` holds the incumbent. The controller tracks both metrics with an EWMA of weight 0.25. Two consecutive deviations above 12% for throughput or 20% for p99 restart the search. Every 64 stable batches, `next()` probes a neighbor and requires two wins to restart. Call `reset()` on known workload changes to skip detection time.

## Build and verify

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/qd_splitter_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DNVME_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The build-slot prefix is a workspace scheduler. With a multi-configuration Windows generator, use `--config Release` for the build and `-C Release` for CTest. Eight tests cover planning, bounds, byte-level scatter parity, reader parity, hysteresis, numerical checks, convergence and allocation counts.

## Benchmark

The CSV covers 1–32 scattered spans per batch. Planning time is the median of five 5,000-build trials. The memory columns time synchronous reads and scatter copies after warm-up, with at least 128 command samples for p99. These host timings vary with machine load.

The NVMe columns are synthetic estimates. The model interpolates QD curves for 4, 256, 512 and 2048 KiB extents at the active depth. It charges 32 KiB of equivalent work per command and combines service times by byte count. The modeled p99 uses a weighted distribution of full commands and tails, with 4% of each class at 1.25 times its mean latency.

The oracle enumerates all 68 settings on the same batch. From reset, the controller settled within 15 observations at **96.8855% of oracle throughput or better** across the 128 uniform and 32 mixed test batches. This result applies to the deterministic model. Physical drive behavior requires measurements on the target device.

### Example Linux Release run

Planning took **8.6–276.1 ns per batch** across 128 rows. The lowest modeled throughput in this uniform-size sweep was **98.41% of oracle**. Selected rows show measured planning and memory timings alongside the device model.

| Slab KiB | Spans | Plan ns | QD | Cap KiB | Model GB/s | Model p99 µs | Memory GB/s | Memory p99 µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 275.9 | 24 | 256 | 1.4600 | 84.16 | 3.2383 | 1.28 |
| 256 | 8 | 134.8 | 16 | 256 | 5.5800 | 469.79 | 3.4278 | 48.11 |
| 256 | 32 | 275.5 | 16 | 256 | 6.2000 | 845.63 | 3.4177 | 89.59 |
| 512 | 1 | 24.8 | 16 | 256 | 4.4370 | 147.70 | 3.5408 | 50.57 |
| 512 | 8 | 108.5 | 12 | 512 | 6.5377 | 1168.55 | 5.9910 | 95.53 |
| 512 | 16 | 107.0 | 12 | 512 | 6.7300 | 1168.55 | 25.1533 | 28.92 |
| 512 | 32 | 275.8 | 12 | 512 | 6.7300 | 1168.55 | 16.2989 | 45.25 |
| 2048 | 32 | 276.1 | 8 | 1024 | 7.1200 | 1472.72 | 9.9860 | 120.73 |
