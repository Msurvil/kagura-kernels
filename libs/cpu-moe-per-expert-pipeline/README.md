# cpu-moe-per-expert-pipeline

A C++20 CPU worker pool for two-stage mixture-of-experts inference. Each expert
can start its Down projection as soon as its own Gate/Up and SwiGLU tiles finish.
The library uses the standard library and platform threads. MIT licensed.

## Use

Link the CMake target `moe::pipeline`. Create a pool once and reuse it.

```cpp
#include <moe/projections.hpp>

void infer(moe::Pool& pool, std::span<const moe::ExpertView> experts) {
    // Two tokens, 256 hidden and output rows, 64/32 rows per tile.
    moe::Projections op({2, 256, 256, 64, 32}, experts);
    pool.run(op.work()); // synchronous, per-expert by default
}
```

Each view borrows contiguous row-major float matrices. For M tokens, hidden
width H, output width O and expert input width D, supply input [M,D], Gate and
Up [H,D], Down [O,H], hidden [M,H] and output [M,O]. Keep the buffers alive
and writable ranges disjoint from each other and all inputs. The kernels compute
`g = Gate x`, `u = Up x`, `h = (g / (1 + exp(-g))) * u` elementwise, then
`y = Down h`. Each row uses one fixed reduction order. AVX2/FMA dispatch is
runtime-checked on x86. Other targets use scalar code. Bit identity applies
between schedules using the same kernels and floating-point environment.

For custom kernels, pass `moe::Work{batch, context, phase1, phase2}` to
`run`. Each noexcept callback receives the context and a zero-based expert,
tile index, token count and worker ID. Write disjoint tiles and read only the
current expert's completed hidden rows. A pool accepts one synchronous caller
at a time. Reuse buffers after return. Bounds are 1–16 experts, 1–8 tokens,
1–256 workers and 1–`moe::max_tiles` tiles per expert per phase. Invalid
dimensions or callbacks throw `std::invalid_argument`. Overlapping submissions
throw `std::logic_error`.

## Scheduling

Both modes distribute Phase 1 by atomic tickets, cycling through the experts.
`moe::Schedule::two_barrier` waits for all workers after Phase 1 and again at
round completion. In `moe::Schedule::per_expert` each producer decrements its
expert's countdown with acquire-release ordering. The last producer publishes
a bit with release ordering. Acquiring that bit makes every hidden row visible
to any worker, which claims a Down tile from the expert's own atomic cursor.
Workers alternate phases when both have work. Ready bits persist for the round,
so an idle worker can safely wait for the next publication.

Task claims are lock-free on 32-bit atomics. Idle threads can park using
C++20 atomic waits. The last worker to finish publishes the completed epoch to
the caller, including all output writes. All pool storage is allocated during
construction. Successful rounds with the supplied kernels allocate no heap
storage.

## Build and verify

Use CMake 3.21 or newer and a C++20 compiler. The commands below use this
workspace's build-slot wrapper. On other hosts omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/per_expert_pipe_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMOE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Use `-DMOE_AVX2=OFF` to force scalar kernels. For a multi-configuration
generator, use `--config Release` for builds and `-C Release` for tests.
The combined address and undefined-behavior sanitizer option targets GCC and
Clang. The nine tests include forced cross-worker overlap, an independent
double-precision reference, bitwise parity, 2,000 rounds of publication stress
and a global C++ allocation counter over 500 rounds.

## Benchmark

The benchmark uses eight experts, two tokens, H = O = 256, four Gate/Up tiles
and eight Down tiles per expert. The hidden matrix occupies 2 KiB per expert.
All input widths are 256 in the uniform case. For skew, expert zero processes
2,048 features per input. Both schedules use identical weights and kernels,
and the benchmark checks hidden and output bits before timing.

After 20 warm-up pairs the benchmark alternates execution order, timing 501
rounds per mode. Speedup divides baseline median wall time by pipeline median
wall time. Batches/s uses total timed duration. Another 201 rounds measure
mean dependency wait per worker, including wake-up latency. This covers the
baseline inter-phase barrier or periods with all Phase 1 tickets claimed and
no published Down work left to claim. It excludes the final rendezvous.
Wait saved is `100 * (1 - pipeline_wait / baseline_wait)`.

### Measured results

Linux x86-64, GCC 13 Release, AVX2/FMA, four logical CPUs on a Ryzen 7 5800X.
The 8- and 12-worker cases oversubscribe this host. The machine was shared
and only 0.5% idle in the two seconds before this run. Preemption can dominate
the timings, especially at 12 workers. Pairs below are baseline / pipeline.
Times are in microseconds and displayed waits are rounded.

| Cost | Workers | Median wall µs | Speedup | Batches/s | Mean wait µs/worker | Wait saved |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 2 | 188.89 / 185.77 | 1.017× | 3085 / 3659 | 32.32 / 0.00 | 100.0% |
| Uniform | 4 | 197.52 / 187.47 | 1.054× | 4237 / 5082 | 49.37 / 0.00 | 100.0% |
| Uniform | 8 | 116.13 / 101.74 | 1.141× | 744 / 1142 | 933.41 / 23.05 | 97.5% |
| Uniform | 12 | 5997.80 / 2995.41 | 2.002× | 208 / 357 | 337.46 / 0.00 | 100.0% |
| Skewed | 2 | 291.52 / 288.58 | 1.010× | 902 / 1121 | 95.30 / 0.00 | 100.0% |
| Skewed | 4 | 295.43 / 285.91 | 1.033× | 1717 / 1994 | 692.47 / 30.69 | 95.6% |
| Skewed | 8 | 379.51 / 325.54 | 1.166× | 462 / 741 | 2630.61 / 30.43 | 98.8% |
| Skewed | 12 | 5719.78 / 2998.78 | 1.907× | 209 / 327 | 1467.98 / 48.34 | 96.7% |

An earlier run on the same host used the same wall-clock timing loop, before
the separate wait report switched from median to mean. At 2, 4, 8 and 12 workers
respectively, uniform speedups were 0.996×, 0.991×, 1.174× and 1.314×.
Skewed speedups were 1.001×, 1.255×, 1.150× and 1.197×. For example, at four
workers skewed latency fell from 117.98 to 94.00 µs, while uniform latency rose
from 54.37 to 54.88 µs. Removing barrier waits can have little net benefit
when the work is already well balanced.
