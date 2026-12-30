# serve-vram-admission-ctrl

A standalone MIT C++20 controller for concurrent inference requests. It accounts for paged KV memory, schedules three priority lanes, and limits starts with a shared token bucket. It uses only the standard library and needs no GPU runtime.

## Integration

Link the CMake target `admission::admission` and include `<admission/controller.hpp>`. One controller manages one KV pool. All page counts use the pool's page size.

```cpp
#include <admission/controller.hpp>

int main() {
    admission::Config limits;
    limits.max_kv_pages = 8192;
    limits.high_watermark = 7200;
    limits.low_watermark = 6000;
    limits.max_concurrency = 48;
    limits.max_queue_depth = 128;
    admission::Controller pool(limits);

    // Priority, input pages, output reservation, token cost
    auto d = pool.try_admit({admission::Priority::Interactive, 32, 16, 1});
    if (d.outcome != admission::Outcome::Admitted) return 1;
    const bool granted = pool.grow(d.ticket, 4);
    pool.release(d.ticket);
    return granted ? 0 : 1;
}
```

| Outcome | Caller action |
| --- | --- |
| `Admitted` | Start work with `d.ticket`. |
| `Queued` | Keep the ticket. Check `pool.inspect(d.ticket).state` for `Active`. The estimated wait is `d.wait_ms`. |
| `RejectedRetryAfter` | Return HTTP 503. Round the positive millisecond delay up to seconds for the Retry-After header. |
| `InvalidRequest` | Correct the priority, footprint, or token cost. No ticket was issued. |

Call `tick()` periodically to advance waiting work during idle periods. Mutating calls accept an optional monotonic timestamp in milliseconds for simulation. Use one time base per controller. Earlier timestamps are clamped to the last observed time. Reads take consistent snapshots without advancing time. `release(ticket)` completes active work or cancels queued or paused work. A released ticket becomes stale, even after slot reuse.

## Memory and scheduling

- **Hard limits.** Every activation and growth checks `active_pages + reserved_output_pages <= max_kv_pages` and `active_reqs <= max_concurrency`. Queued and swapped work holds no resident capacity. Request footprints must be positive and fit the pool. `snapshot().peak_kv_pages` includes reservations.
- **Decode.** Call `grow(ticket, pages)` before allocating additional pages. It consumes the ticket's reservation first. A failed growth moves no requests and grants no pages. After freeing resident pages, call `shrink(ticket, pages)`. Shrinking releases capacity without replenishing the reservation.
- **Pressure.** Watermarks count resident pages, with `0 < low_watermark < high_watermark <= max_kv_pages`. Growth above high or beyond the hard budget pauses eligible Batch requests in reverse activation order, excluding the growing ticket. High is a soft target. Below low, FIFO restoration begins, subject to slots, full footprint and high. A job above high may resume alone. New Batch starts wait during recovery. After one aging interval, paused work blocks fresh starts until it can resume, and aged resumes are protected from repeated eviction.
- **Runtime handoff.** Supply both synchronous `SwapHooks` to actually evict and restore KV. They run under the lock, must succeed without reentry, and must coordinate with in-flight decode. Without hooks the controller models the transitions only. The runtime owns physical memory, synchronization with workers and disposal of canceled swaps.
- **Fairness.** FIFO lane heads compete in Interactive, Batch, Background order. Each `aging_interval_ms` promotes a waiter one level. Older arrivals win ties. The winning head can hold capacity for a large request, preventing smaller arrivals from starving it. Progress assumes time advances, dispatch runs, and active jobs eventually release capacity.
- **Rate and overload.** The initially full bucket earns `tokens_per_second` millitokens per millisecond. Cost must be between one and `burst_tokens` and is charged once at first activation. Wait hints combine token backlog with estimated service waves using `service_time_ms`. A zero queue depth rejects immediately when blocked. Concurrency, rate, burst, aging interval and service estimate must be positive.
- **Concurrency.** One mutex serializes transitions. Construction preallocates `2 * max_concurrency + max_queue_depth` slots, including swap space. Hot paths allocate no heap storage internally. Dispatch compares at most three heads per promotion. Growth scans active Batch tickets only under pressure.

## Build and test

Use CMake 3.20+ and a C++20 compiler. The commands below use the workspace's `oss-build-slot` wrapper. Omit the wrapper on a standalone host. Sanitizers require GCC or Clang on a Unix-like system.

```sh
oss-build-slot cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/admission_ctrl_bench

oss-build-slot cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DADMISSION_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Nine tests cover admission, token arithmetic, aging, swap hysteresis, integer boundaries, 30,000 deterministic reference-model steps, eight-thread contention, allocation counting over 10,000 cycles and repeatable overload recovery.

## Measured Release results

Linux x86-64, GCC 13.3, single thread. Each figure is the median of seven trials after warmup, with 640,000 operations per phase per trial. Explicit-time phases amortize timer reads over 64 calls. The pair test uses the default clock on every call. Timings depend on the host.

| Operation | Measured |
| --- | ---: |
| Admit, explicit time | 15.00 ns/op |
| Release, explicit time | 9.75 ns/op |
| Admit and release, steady clock | 67.37 ns/pair |
| Steady-clock throughput | 14.84 million pairs/s |

The deterministic simulation runs 2,000 requests/s for 500 ms, 6,000/s for 1,000 ms, then 2,000/s for 800 ms. Each job needs 6 ms of active service and grows from 12 to 16 pages. Limits are 20 slots, 3,200 tokens/s and an eight-token burst. Latencies use simulated time and exclude rejected requests.

| Storm metric | Measured |
| --- | ---: |
| Arrivals / completed / rejected | 8,600 / 5,648 / 2,952 |
| Rejections outside spike / maximum retry hint | 0 / 24 ms |
| Peak committed pages / cap violations | 320 of 320 / 0 |
| Peak queue / pause-resume pairs | 64 of 64 / 642 |
| p99 wait / p99 completion / maximum completion | 25 / 31 / 33 ms |
| Time after spike until queue and paused set emptied | 61 ms |
