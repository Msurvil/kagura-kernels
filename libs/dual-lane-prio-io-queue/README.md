# dual-lane-prio-io-queue

A standalone C++20 asynchronous block reader with foreground demand reads and
background prefetch. MIT licensed. Requires only the standard library and OS APIs.

## Build and verify

Use CMake 3.20+ and a compiler with C++20 atomic wait support.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_dual_lane_io

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DDUAL_LANE_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

With Visual Studio, add `--config Release` to the build and `-C Release` to
CTest. The combined ASan/UBSan option targets GCC and Clang. Linux tests ran
with GCC 13 and Clang 18. The Windows targets were cross-compiled with MinGW-w64.
Native Windows execution and MSVC remain unverified.

## Use

Link the CMake target `dual_lane_io` and include `<dual_lane/scheduler.hpp>`.

```cpp
using namespace dual_lane;
Scheduler io("blocks.bin");
auto speculative = io.read(Lane::Background, 1 << 20, 28 << 20, 7);
auto demand = io.read(Lane::Foreground, 0, 64 << 10);
IoResult page = demand.wait_one();
if (page.error) throw std::system_error(page.error);
auto bytes = page.data();  // Keep page alive while using the span.
io.cancel_background_before(8);
auto status = speculative.try_poll();  // Empty until terminal.
```

- Each token identifies one operation. Copies can wait independently. Results
  share immutable storage. Short reads indicate EOF. Invalid ranges and prefetches
  larger than the configured background budget throw `std::invalid_argument`.
- `cancel()` returns true for the first accepted cancellation. The monotonic
  epoch watermark also rejects late prefetches with older epochs. Cancelled reads
  return `std::errc::operation_canceled` with no data. Dropping a token allows
  the read to continue. Scheduler destruction cancels outstanding work and joins
  both pools. Tokens and results can outlive the scheduler.
- Each FIFO has its own file handle, lock and workers. A token waits on its own
  completion flag. No foreground path takes the background lock. Windows uses
  separate IOCPs, requests normal/low priority hints and calls `CancelIoEx`.
  POSIX workers use `pread`. An active POSIX call can finish before cancellation
  takes effect. Device contention and kernel scheduling can still affect latency.
- `Options` defaults to 2 foreground and 4 background workers. While any demand
  is queued or active, new prefetch admissions use half of both
  `max_bg_inflight_bytes` (64 MiB) and `max_bg_inflight_requests` (4), rounded
  down with a minimum of one. Existing reads retain their reservations until
  completion. A large FIFO head can wait for demand to subside. Buffers are
  allocated on admission. Queue metadata and retained results are outside these
  limits. `stats(lane)` reports queue depth, reservations, peaks and live objects.

## Head-of-line blocking

The `hol` test stalls two 28 MiB simulated reads until cancellation, queues
three more and starts a background waiter. It verifies every byte of four
64–512 KiB demand reads while all five prefetches remain pending. The simulator
returns byte `offset % 256` and injects fixed per-lane and size-dependent delays.
Other tests cover concurrent real-file reads, EOF, cancellation races, admission
limits, shutdown, resource release and eight concurrent producers.

One Linux GCC 13 Release (`-O3`) run of `bench_dual_lane_io` measured the following.

| Simulated workload | Foreground p50 (ms) | p95 (ms) | p99 (ms) | Aggregate GB/s |
| --- | ---: | ---: | ---: | ---: |
| Shared FIFO and batch lock | 19.752 | 20.503 | 21.717 | 2.960 |
| Isolated lanes | 0.306 | 0.536 | 0.560 | 3.017 |

After warmup the benchmark pairs 100 bursts per mode on the same pools. Each
burst admits two 28 MiB prefetches before timing one 64, 128, 256 or 512 KiB
demand read. The baseline holds a shared mutex through the batch wait. Both
modes inject 100 µs plus 500 µs/MiB per read. Throughput counts all bytes over
full burst wall time in decimal GB/s. These figures include CPU buffer fills and
host scheduling. Physical storage performance requires separate measurement.
