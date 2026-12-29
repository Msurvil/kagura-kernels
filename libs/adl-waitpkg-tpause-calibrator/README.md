# adl-waitpkg-tpause-calibrator

A zero-dependency C++20 static library for x86 timed waits from **500 ns to 50 µs**, inclusive. It measures TSC ticks per nanosecond, prepares reusable waits and compares wakeup error across TPAUSE, PAUSE, busy spin and `std::this_thread::yield()`. [MIT licensed](LICENSE).

## Use

Add this directory with CMake's `add_subdirectory` and link your target with `target_link_libraries(my_app PRIVATE adl::waitpkg)`. The library requires no global instruction-set flags. Tests and benchmarks default to off when used as a subdirectory.

```cpp
#include <adl/waitpkg.hpp>

int main() {
    using namespace std::chrono_literals;
    namespace wp = adl::waitpkg;

    const wp::calibrator cal;
    const auto plan = cal.prepare(5us, wp::strategy::c0_2);
    if (!plan) return 1;

    for (int i = 0; i < 100; ++i) {
        plan->wait();
    }
}
```

- `probe()` reports CPUID TSC, invariant TSC and WAITPKG (leaf 7, subleaf 0, ECX bit 5). `strategy::c0_2` and `c0_1` request TPAUSE controls 0 and 1. Both fall back to `pause` (`_mm_pause` on x86) when WAITPKG or usable TSC timing is absent. `plan->method()` reports the selected strategy. You can also request `pause`, `spin` or `yield` directly.
- Construct the calibrator once outside the timing loop. It takes seven samples around 2 ms sleeps, using actual elapsed `steady_clock` time and fenced TSC reads. At least four rates must agree within 1% of the median. `ticks_per_ns()` returns the rate and `to_nanoseconds(ticks)` converts a tick count. If calibration fails or you select `time_source::steady`, the rate and plan ticks are zero, conversion returns `std::nullopt` and waits use the monotonic clock.
- `prepare()` rounds up to whole TSC ticks. `wait()` rechecks elapsed ticks after interrupts or OS-limited waits, keeping the original deadline. The OS may restrict C0.2 or shorten an individual TPAUSE. The hint cannot guarantee a particular power state.
- `tune()` measures 31 calls and corrects the interval by up to 25%. It keeps a correction only if a second sample of 31 calls brings the median closer to the target. **Tuned waits can finish early.** With steady-clock timing, tuning returns the unadjusted plan. Both factories reject unknown strategies and out-of-range targets with `std::nullopt`.

Plans own their timing data and need no allocation or CPUID in `wait()`. Use them on CPUs with the same features and a synchronized, stable TSC. Recalibrate if the rate changes, particularly when the invariant bit is clear. Automatic mode assumes user-mode TSC access and truthful CPUID. Select `time_source::steady` to skip direct TSC reads and TPAUSE. Scheduling can delay any wait.

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC 19.44 on x86-64. MSVC uses `_tpause`. GCC and Clang encode TPAUSE directly. The commands below use the shared host's `oss-build-slot` wrapper. Omit that prefix on other machines.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release --output-on-failure -j1
./build-rel/waitpkg-bench --samples 5000
./build-rel/waitpkg-bench --samples 5000 --tune
```

With Visual Studio the executable is `build-rel/Release/waitpkg-bench.exe`. Set `ADL_BUILD_TESTS` or `ADL_BUILD_BENCH` to `OFF` to omit either. For Linux ASan and UBSan use a separate Debug build with `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"`.

## Wakeup jitter

Each row uses 64 warmups, then measures each `wait()` with `steady_clock`. Jitter is the absolute difference between elapsed and requested nanoseconds, including timing overhead. The benchmark prints nearest-rank P50/P95/P99 and a separate early-return count. Spin polls the counter continuously. Yield calls `std::this_thread::yield()` until the deadline.

Measured on a Ryzen 7 5800X under KVM, Linux x86-64, GCC 13.3 Release, pinned with `taskset -c 2`. The guest reported **WAITPKG=0**, so both TPAUSE requests selected PAUSE. On hardware exposing WAITPKG the benchmark reports C0.2 and C0.1 separately. The full-interval run measured 3.800004 ticks/ns with 5,000 samples per cell and no early returns.

**P50 / P95 / P99 absolute error in ns**

| Target (µs) | PAUSE fallback | Busy spin | Yield |
| ---: | ---: | ---: | ---: |
| 0.5 | 80 / 90 / 110 | 70 / 70 / 80 | 300 / 570 / 620 |
| 1 | 80 / 90 / 100 | 70 / 80 / 90 | 540 / 1030 / 1100 |
| 2 | 70 / 90 / 110 | 70 / 80 / 90 | 280 / 1060 / 1130 |
| 5 | 80 / 110 / 7090 | 70 / 110 / 1800 | 240 / 1070 / 5230 |
| 10 | 70 / 90 / 1350 | 70 / 80 / 120 | 330 / 910 / 4630 |
| 20 | 90 / 100 / 1710 | 70 / 80 / 110 | 610 / 710 / 910 |
| 50 | 70 / 110 / 2240 | 70 / 100 / 3120 | 590 / 800 / 6360 |

With `--tune`, the 5 µs PAUSE result was **10 / 10 / 520 ns** with 35 early returns out of 5,000. At 2 µs it was **10 / 10 / 20 ns** with 4,526 early returns. Use `prepare()` when preserving the full interval matters. Tail latency varies with host load and scheduling.
