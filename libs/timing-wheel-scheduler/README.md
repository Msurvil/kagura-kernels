# timing-wheel-scheduler

Header-only C++20 timeout scheduler for request deadlines, SSE heartbeats and idle session expiry. MIT licensed, with only the C++ standard library required. Use one wheel per event loop.

Add `include/` to your include path, or use `add_subdirectory(timing-wheel-scheduler)` and link `timing_wheel::scheduler`.

```cpp
#include <timing_wheel/timing_wheel.hpp>

int main() {
    timing_wheel::TimingWheel wheel(100'000, 1'000); // capacity, initial tick
    auto timeout = wheel.schedule_after(250, 42);    // delay, user tag
    if (!timeout) return 1;

    bool expired = false;
    if (auto next = wheel.next_expiry_tick()) {
        // An event loop can sleep until *next or an earlier I/O wakeup.
        wheel.advance_to(*next, [&](auto deadline, auto tag) {
            expired = deadline == 1'250 && tag == 42;
        });
    }
    return expired ? 0 : 1;
}
```

## Contract and cost

- Ticks and tags are unsigned 64-bit integers. Supply monotonic time in consistent units. The 256 × 64 × 64 × 64 wheel accepts delays from zero through 67,108,863 ticks (18 h 38 min at 1 ms). Absolute ticks never wrap.
- Construction preallocates an intrusive node slab. Wheel operations allocate nothing afterward. Callbacks control their own allocations. Both scheduling and cancellation take O(1). Exhaustion, excessive delay or tick overflow returns an invalid handle. `cancel(handle)` returns false for stale or inactive handles. Handles belong to their originating wheel. A slot retires before its 64-bit generation can wrap.
- `advance_to(t, callback)` fires through tick `t` inclusively, in deadline order and FIFO for ties. Occupancy bitmaps skip empty intervals. Each timer moves down at most three levels, giving amortized O(1) work per timer plus callback cost. A cascade of k timers takes O(k).
- During a callback, `now_tick()` equals the deadline and the slot is already free. Callbacks may cancel peers or schedule timers. Zero delay fires on the next advance, or later in the current advance when scheduled inside a callback. Avoid endlessly rescheduling at zero. Backward and nested advances return false. Callback exceptions propagate with the wheel left at the firing tick.
- `next_expiry_tick()` returns an exact absolute tick or `std::nullopt`. It normally takes O(1). If cancellation invalidated a cached minimum, the next query needing it scans just that coarse bucket. `verify_invariants()` checks links, placement, bitmaps, minima and slab accounting in O(capacity + slots).

## Build and test

Use CMake 3.21+ and a C++20 compiler. The commands below use single-configuration builds.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_timing_wheel

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DTIMING_WHEEL_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

On MSVC use `--config Release` for the build and `-C Release` for CTest. Combined ASan and UBSan require GCC or Clang in GNU mode.

## Measurements

Median ns/op over 11 runs after warmup on Linux x86-64, AMD Ryzen 7 5800X, GCC 13.3, `-O3 -DNDEBUG`. Both schedulers reserve storage before measurement and use the same seeded delays from 0 to 59,999 ticks. Each run checks the exact callback sequence.

| Timers | Scheduler | Schedule | Cancel | Advance | Mixed drain |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 10,000 | TimingWheel | 4.68 | 6.46 | 18.17 | 9.54 |
| 10,000 | std::priority_queue | 16.32 | 0.59 | 57.46 | 59.57 |
| 100,000 | TimingWheel | 4.51 | 9.35 | 27.52 | 15.82 |
| 100,000 | std::priority_queue | 10.46 | 0.69 | 79.55 | 83.60 |

Advance drains all timers in one call. A separate batch cancels half in random order, then drains the remainder. Cancel is per cancellation and both drains are per original timer. The heap uses lazy cancellation with a flag per dense tag, so its mixed drain includes popping cancelled entries. The wheel immediately unlinks and recycles each cancelled slot.
