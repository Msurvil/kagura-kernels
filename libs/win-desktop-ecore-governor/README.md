# win-desktop-ecore-governor

A standalone MIT C++20 library for Windows and Linux. It keeps compute workers off the last four physical E-cores by default. On an 8P+12E machine that leaves 8P+8E for compute. The OS remains free to schedule the compositor, UI and other processes wherever it chooses. The reservation applies only to workers that successfully pin through this governor.

## Use

Add this directory with CMake's `add_subdirectory` and link `ecore::governor`. Detect the topology before narrowing the calling thread's affinity. Start one worker for each index in `[0, worker_count())`.

```cpp
#include <ecore/governor.hpp>

ecore::DesktopCoreGovernor governor(ecore::Topology::detect(),
                                    {.reserved_tail_ecores = 4});

void worker(std::size_t index, void (*run_batch)()) {
    if (!governor.pin_worker(index)) {
        governor.stop();
        return;
    }
    while (governor.wait_until_active(index)) {
        run_batch();
    }
}

void on_desktop_sample(std::chrono::microseconds jitter) {
    governor.report_jitter(jitter);
}
```

Use one probe writer and short batches. A sample above 2,000 µs parks one more compute E-core at the next batch boundary. Three consecutive samples in [0, 1,000] µs restore one core. Intermediate or negative samples reset recovery. Configure these limits with `jitter_watermark`, `recovery_watermark` and `recovery_samples`. P-cores stay active until shutdown. Call `stop()` to release all waiters, then join the workers and probe before destroying the governor.

- Slots map to logical CPUs, P first. All siblings of an E-core park together. Poll `worker_active(i)` for nonblocking integration. Pinning sets affinity independently of parking. Invalid slots and OS pin failures return false.
- Call `DesktopCoreGovernor::set_priority(ecore::Priority::background)` or use `foreground` from the affected thread. Windows requests below-normal or normal priority. Linux requests nice +5 or 0. Check the result because raising priority may require privileges.
- Setup allocates storage. Sampling, mask access, activity checks and pinning reuse it. The allocation test counts ordinary and aligned C++ allocations after construction.

## Topology and masks

Windows reads physical cores, efficiency classes and group masks with `GetLogicalProcessorInformationEx`. Bit `64 * group + processor` identifies a logical CPU. Linux uses the caller's allowed CPU IDs directly and groups SMT siblings from sysfs. It prefers complete, varying CPU capacity data. Its maximum-frequency fallback splits at the largest gap of at least 10% of the higher rate to tolerate boost differences. Missing or inconclusive data produces one homogeneous tier.

The highest class forms the performance tier. E-cores are ordered by their lowest visible CPU ID. The reserve is clamped to the E-core count, so homogeneous and single-core machines keep every CPU available. `compute_mask()` and `desktop_mask()` are disjoint and together cover every detected CPU, including parked slots. IDs from 0 through 4095 are supported.

For deterministic inputs use `Topology::synthetic(8, 12)`, `Topology::synthetic(8, 8, 2)` for two threads per P-core, or `Topology::synthetic(16)`. Supply explicit `Core` records for sparse IDs or to override inferred tiers. Empty topologies, duplicate or invalid IDs and invalid recovery settings throw `std::invalid_argument`.

## Build and verify

Use CMake 3.21 or later with a C++20 compiler. These Linux commands use the workspace's build wrapper. The library itself needs only the standard library and native OS APIs.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DECORE_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/ecore_governor_bench
```

For MSVC 19.44 use an x64 CMake configuration. Select Release with `--config Release` for the build and `-C Release` for CTest. The sanitizer option targets Linux.

## Release benchmark

One Linux x86-64 run with GCC 13.3 detected four homogeneous physical cores, four logical CPUs and no reserved cores. Timings include the system call and rescheduling. The worker alternated between CPUs 0 and 3 for 100 warm-up calls and 5,000 timed calls.

| Measured operation | Result |
| --- | ---: |
| Affinity switch median | 9,740 ns |
| Affinity switch p99 | 16,680 ns |
| Affinity switch mean including outliers | 19,507.66 ns |
| Jitter update and active count read, one writer, no sleepers | 443.15 million/s |

The **simulated** 8P+12E compositor replayed 50,000 frames with seed 2026. Each frame waits for four parallel tasks on the last four E-cores. Each task takes 400–999 µs and waits an additional 0–3,999 µs if a compute worker occupies its CPU. Adaptive runs feed the longest wait back to the governor.

| Simulated policy | Frame p99 |
| --- | ---: |
| All cores occupied | 4,887 µs |
| Adaptive parking alone | 4,654 µs |
| Four E-cores reserved with adaptive parking | 998 µs |

The 79.58% reduction relative to unrestricted compute depends on this placement and wait model. Actual desktop latency requires measurement on the target machine.
