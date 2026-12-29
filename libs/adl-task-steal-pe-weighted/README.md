# adl-task-steal-pe-weighted

An MIT-licensed C++20 scheduler for uneven mixture-of-experts row blocks. It uses
only the standard library and platform threads. It requires lock-free 64-bit
atomics and a C++20 implementation of atomic wait/notify.

## Use

With CMake 3.20+, add this directory with `add_subdirectory` and link
`adl::task_steal`. The library builds independently of the tests and benchmark.

```cpp
#include <adl/task_steal.hpp>
#include <array>

int main() {
    using namespace adl;
    constexpr auto p = Core::performance, e = Core::efficiency;
    Scheduler pool(std::array{p, p, e, e});
    const std::array experts{Expert{37}, Expert{0}, Expert{11}};
    std::array<std::array<int, 37>, 3> out{};
    pool.dispatch(experts, 4, [&](std::size_t, Tile t) noexcept {
        for (auto row = t.row_begin; row < t.row_end; ++row)
            out[t.expert][row] = 1;
    });
    return out[2][10] == 1 ? 0 : 1;
}
```

- Worker 0 is the caller. The other workers persist. Supply the core types in
  worker order. The application controls affinity. To pin each worker once,
  dispatch one tile per worker under `Policy::uniform_static` and set affinity
  in that callback. Keep the same calling thread when using affinity.
- Use one dispatcher per pool. The shared `noexcept` callback must tolerate
  concurrent calls and leave the expert descriptors unchanged. Dispatch returns
  after all writes are visible. Avoid reentry and dependencies between tiles.
- `Tile::index` counts blocks across experts in input order. Row indices are
  local to one expert, with an exclusive end. Empty experts are skipped and
  the last block can be short. Choose enough blocks to keep workers busy.
  A running callback cannot be split or stolen.
- Constructor storage covers `Options::max_experts` (default 256). Successful
  dispatches allocate no scheduler storage. Tile height and `units_per_row`
  must be positive. Invalid parameters throw `std::invalid_argument`. Exceeding
  expert capacity or `UINT32_MAX` total tiles throws `std::length_error`.

## Scheduling and calibration

The default `Policy::weighted_steal` divides the global block count in proportion
to each worker's weight (P = current ratio, E = 1). Largest remainders receive
the extra blocks. Each worker owns one contiguous interval. Owners pop from the
front, then visit other workers in circular order and steal from the tail.

Both 32-bit endpoints share one atomic word. A successful compare-and-exchange
claims one block, including when multiple workers race for the last block.
Ranges only shrink within a dispatch. Each deque occupies its own 64-byte line,
separate from worker statistics. Claims are lock-free. Job publication and
completion use release/acquire synchronization and may block.

For each core class, throughput is total completed work divided by total time
inside callbacks. Work is rows times `Expert::units_per_row` (default 1). Use
relative costs such as projection widths for unequal experts. These costs
normalize speed samples. Initial shares are measured in blocks.
After each weighted dispatch, the next P:E ratio is

```text
sample = clamp(P throughput / E throughput, 1/16, 16)
ratio  = ratio + alpha * (sample - ratio)
```

`Options` defaults to `initial_ratio = 2` and `alpha = 0.2`. The initial ratio
must be within the sample bounds. Alpha spans [0, 1], with zero freezing the
estimate. Missing work or time in either class skips the update.
`Policy::weighted_static` disables stealing. `Policy::uniform_static` uses equal
shares and skips calibration. Between dispatches, inspect `ratio()` and
`stats(worker)` for the next estimate, initial interval, completions, steals,
work units and callback time.

## Build and verify

The commands below use the host's build semaphore. On machines without it,
remove the `oss-build-slot` prefix. Use a recent GCC, Clang or MSVC 19.44.
For Visual Studio generators, add `--config Release` to the build and
`-C Release` to CTest. The sanitizer option uses GCC or Clang.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/adl_bench 3000 PPEE

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DADL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The 11 CTests include an independent tile map and atomic hit counts. The seeded
stress run covered **790,929 tiles in 10,000 dispatches with zero missing or
duplicate tiles**. Replacing global C++ new operators counted **zero allocations
in 3,000 dispatches** across all three policies, including the first call.

The example kernel checks CPU and OS vector support at runtime. Separate AVX2
and AVX-VNNI translation units implement unsigned-byte by signed-byte dot
products. VNNI requires CPUID leaf 7, subleaf 1, EAX bit 4. Tests compare
available kernels to a wide scalar reference, including extreme values,
unaligned tails and 32-bit wraparound. `-DADL_ENABLE_SIMD=OFF` builds only
the scalar example. The scheduler itself uses no SIMD instructions explicitly.

## Measured dispatch latency

Linux VM, four AMD Ryzen 7 5800X vCPUs, GCC 13.3 Release, AVX2, unpinned
`PPEE` labels. This host has no physical P/E distinction. The simulated case
repeats each E worker's projection twice under both policies.

Each run used 50 warmup pairs and 3,000 timed pairs per workload, alternating
policy order on the same pool. Timing covers synchronous dispatch. Output
clearing and comparison with the scalar reference are outside the timer.
Eight experts have 512 rows total, four rows per tile and 512 input features.
The balanced case uses 32 output columns throughout. In the skewed case one
128-row expert has 160 columns and the others have eight.

| Workload | Uniform static p50 / p99 (µs) | Weighted + steal p50 / p99 (µs) | Median p99 reduction | Range of reductions |
|---|---:|---:|---:|---:|
| Balanced | 125.4 / 222.9 | 104.3 / 194.4 | 17.3% | 0.2% to 41.6% |
| Skewed | 267.4 / 480.3 | 142.0 / 271.2 | 23.2% | −36.3% to 56.9% |
| Skewed, simulated 2× E work | 502.6 / 973.7 | 173.9 / 557.5 | 43.5% | 1.1% to 69.9% |

Each column reports its own median across five runs. Each run computes
nearest-rank p99 and then `100 × (1 − weighted p99 / static p99)` before
aggregation. Skewed p99 regressed in one run. Host scheduling and preemption
can dominate these short dispatches. Measure on the target hardware with
representative tiles before relying on a tail-latency gain.
