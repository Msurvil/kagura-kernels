# perf-zero-leak-vram-rss-guard

A standalone MIT C++20 library for checking what an inference lifecycle retains after teardown. It measures process RSS, virtual address space and open descriptors or handles. Callbacks supply VRAM bytes and the count of sockets in `CLOSE_WAIT`. No device SDK or third-party library is required.

## Run an audit

Use CMake 3.21 or newer, add this directory with `add_subdirectory`, and link your target to `leak_guard::leak_guard`. Tests and the benchmark default to off when embedded.

```cpp
#include <leak_guard/report.hpp>
#include <iostream>

int main() {
    using namespace leak_guard;
    std::uint64_t device_bytes = 0;
    Counter vram{[](void* p) -> std::optional<std::uint64_t> {
        return *static_cast<std::uint64_t*>(p);
    }, &device_bytes};
    ResourceSampler sampler(vram);
    GuardConfig config{.warmup_iterations = 5, .measured_iterations = 100,
                       .require_vram = true};
    const auto report = LeakRegressionGuard(config).run(sampler, [&] {
        device_bytes += 65536;
        // Replace this simulation with load, inference, synchronization and teardown.
        device_bytes -= 65536;
    });
    std::cout << to_json(report) << '\n';
    return report.exit_code();
}
```

Pass a second `Counter` to `ResourceSampler` for socket counts. Keep each context alive throughout the run. An absent callback skips that metric unless `require_vram` or `require_close_wait` is set. A configured callback returning `std::nullopt` fails the audit. A reading of zero is valid.

On Linux the sampler converts the first two fields of `/proc/self/statm` from pages to bytes and counts numeric entries in `/proc/self/fd`, excluding its own descriptor. Windows uses the process working set, the handle count and a walk of reserved and committed address regions. Process counters can include concurrent activity. Run in isolation and wait for asynchronous cleanup before returning from each lifecycle.

## Decision rule

The guard runs **N** warm-ups, takes a baseline, then samples after each of **M** measured cycles. Defaults are 3 and 20. N can be zero and M must be at least one. The M + 1 readings include any growth on the first measured cycle. For reproducible replay, pass a `MockSampler` backed by a live span of those readings and call `reset()` before reusing it.

For each available metric the guard fits an ordinary least squares line over indices 0 through M. It checks both the slope per iteration and the exact final minus baseline delta. **Either value strictly above its limit fails the run.** Equality passes. All limits default to zero. Slopes must have finite, nonnegative limits. Byte counters use bytes and the other counters use counts.

| Resource | Slope limit | Delta limit |
|---|---|---|
| RSS | `max_rss_slope` | `max_rss_delta` |
| Virtual memory | `max_virtual_slope` | `max_virtual_delta` |
| FDs or handles | `max_fd_slope` | `max_fd_delta` |
| VRAM | `max_vram_slope` | `max_vram_leak_bytes` |
| CLOSE_WAIT | `max_close_wait_slope` | `max_close_wait_delta` |

Choose enough warm-ups to let one-time allocator or model caches settle. Growth after the baseline counts even if it later levels off. Calibrate both RSS limits against clean runs if page accounting fluctuates. The guard uses constant space and no heap allocations while sampling and fitting. User code and report formatting can allocate.

| Exit | Meaning |
|---|---|
| 0 | All observed metrics passed |
| 1 | One or more limits exceeded |
| 2 | Invalid configuration, failed lifecycle or read, missing required metric, or changed metric availability |

The lifecycle may return `void` or `bool`. A false return or an exception aborts the run. `to_json(report)` and `to_markdown(report)` include progress, limits and per-resource results. JSON uses a null observation for skipped metrics and incomplete runs. The exit code distinguishes these cases.

## Build and verify

The commands use this workspace's `oss-build-slot` wrapper. Omit the wrapper on a standalone host.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLEAK_GUARD_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/leak_guard_bench
./build-rel/leak_guard_bench --audit clean json
./build-rel/leak_guard_bench --audit fd markdown
```

Use `--config Release` for multi-configuration builds and `-C Release` for their tests. The sanitizer option is for Linux GCC or Clang. The audit examples run deterministic simulations and return 0 and 1 respectively. Scenario names are `clean`, `rss`, `virtual`, `fd`, `vram` and `close-wait`. Without arguments, the benchmark succeeds when every classification matches the injected behavior.

## Release measurements

On Linux x86-64 with GCC 13.3 in Release mode, the native sampler averaged **11.820 µs/sample** (84,600 samples/s) over 20,000 samples with three open descriptors, after 200 priming calls. The cost varies with descriptor count and host load.

The simulated runs below measure the guard with in-memory counters. Each run uses four warm-ups and 128 measured iterations. Each memory leak adds 64 KiB per iteration. Each count leak adds one per iteration.

| Scenario | µs/run | Measured cycles/s | Runs flagged |
|---|---:|---:|---:|
| Clean after warm-up | 2.861 | 44,738,812 | 0/2,000 |
| RSS | 3.389 | 37,768,574 | 2,000/2,000 |
| Virtual memory | 3.374 | 37,934,738 | 2,000/2,000 |
| FDs | 3.308 | 38,693,543 | 2,000/2,000 |
| VRAM | 3.313 | 38,631,480 | 2,000/2,000 |
| CLOSE_WAIT | 3.253 | 39,343,281 | 2,000/2,000 |

These deterministic scenarios yielded 100% detection and 0% false positives. Real workloads depend on the chosen warm-up window, measurement noise and thresholds.
