# cpu-perf-counter-rdtscp-prof

A standalone C++20 scoped profiler with fixed storage, calibrated timestamps and
mergeable HDR histograms. MIT licensed. Link the CMake target
`rdtscp_prof::rdtscp_prof` or compile the four files in `src/` with `include/`
on the header search path.

```cpp
#include <rdtscp_prof/profiler.hpp>
#include <iostream>

int main() {
    using Profile = rdtscp_prof::CycleProfiler<4>;
    auto& p = Profile::local();
    const auto frame = p.add_bucket("frame");
    const auto decode = p.add_bucket("decode", frame);
    if (decode == rdtscp_prof::invalid_bucket) return 1;
    {
        const auto outer = p.scope(frame);
        const auto inner = p.scope(decode);
        // Do work here.
    }
    p.write_ascii(std::cout);
}
```

## Recording and merging

- `scope(id)` reads at entry and exit, including exception unwinding. For a loop
  of adjacent events, create `auto steps = p.sequence();` before the loop and
  `const auto event = steps.scope(id);` inside each iteration. Each guard ends
  one interval. The first starts at sequence creation, subsequent ones at the
  previous exit. Gaps and accounting time belong to the next interval. Keep
  these guards non-overlapping and destroy them before the sequence.
- Each thread owns one `local()` per capacity. Explicit instances work too.
  Each bucket reserves about 30 KiB, so prefer thread-local or static storage
  for large capacities. Recording uses no locks or heap allocations.
- Register parents first. Names are copied, case-sensitive, 1–63 printable ASCII
  characters excluding `/`. Repeating a sibling name returns its ID. Invalid
  input or capacity exhaustion returns `invalid_bucket`. Invalid guards do
  nothing. `reset()` keeps names and clears samples.
- Use one writer per instance. Merge quiescent workers with `total.merge(worker)`.
  Merge thread-local instances before thread exit and synchronize access to a
  shared destination. An empty destination adopts the layout. Otherwise names,
  parents and registration order must match. Layout errors and 64-bit count
  overflow return `false` without changing the destination.
- `row(id)` exposes one bucket. `write_ascii`, `write_csv` and `write_json` take an
  output stream and show full paths. Totals are inclusive. The percentage uses
  the immediate parent's total, with 100 for a nonzero root and 0 for a zero
  denominator. Overlapping children can exceed 100% in aggregate.

## Clock and accuracy

On x86-64 the first use checks CPU support and takes the median of five 3 ms
measurements against `steady_clock`. An independent 8 ms measurement must agree
within 0.5%. Reads use `RDTSCP` followed by `LFENCE`. TSC ticks measure elapsed
time, including preemption. They can differ from core instruction cycles.
Use a synchronized TSC across cores. A backwards interval records zero.

On unsupported hardware or failed calibration the clock uses monotonic
nanoseconds. Use `-DRDTSCP_PROF_FORCE_STEADY=ON` to force this mode.
`clock_info().uses_rdtscp` identifies the active clock. Divide a difference of
`read_cycles()` values by `tsc_ghz()` to obtain nanoseconds (fallback scale 1).

`record_ticks(id, value)` accepts the full unsigned 64-bit range, including
0–10 seconds at the calibrated rate. Histograms store exact counts, extrema
and a two-word total. Values below 128 ticks are exact. Each higher octave has
64 equal bins. Nearest-rank P50/P95/P99 use integer bin midpoints, so relative
error is at most 1/128 (0.78125%) for positive ticks. Zero is exact. Merging
adds all bins before percentile selection and conversion to microseconds.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands below use the workspace build
wrapper. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/rdtscp_prof_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie" \
  -DCMAKE_EXE_LINKER_FLAGS="-no-pie"
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

## Measured results

Linux x86-64 VM, GCC 13.3 Release, 3.80000248 GHz TSC, pinned with
`taskset -c 0 ./build-rel/rdtscp_prof_bench`. Each row is the median of seven
passes of 1,000,000 events, measured by wall clock without subtracting a
baseline. Calibration and reporting run outside the timed loops.

| Operation | ns/event | Million events/s |
| --- | ---: | ---: |
| Serialized RDTSCP read | 22.158 | 45.13 |
| Two serialized reads | 44.069 | 22.69 |
| Histogram record | 2.407 | 415.45 |
| Contiguous RAII scope, one read + record | 24.547 | 40.74 |
| Independent RAII scope, two reads + record | 44.638 | 22.40 |

Contiguous scopes met the 25 ns target on this host. Independent scopes
exceeded it because the two serialized reads alone took 44.069 ns.
Repeat the benchmark on the deployment CPU to check its timing budget.

All nine tests passed in GCC and Clang Release builds and under ASan+UBSan.
The median timing difference against `steady_clock` was 0.003403%. The largest
relative percentile error against sorted samples was 0.775194%. The allocation
test observed zero calls to allocation operators during 100,000 iterations,
merging, row generation and reset.
