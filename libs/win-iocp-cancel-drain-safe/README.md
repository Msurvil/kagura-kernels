# win-iocp-cancel-drain-safe

A standalone MIT C++20 library for canceling batches of asynchronous file reads. A fixed pool owns the buffers and native request records. **Only final completion can release a submitted read**, even when cancellation reports that the request has already finished.

## Use

Link the CMake target `safe_io`. The library uses the standard library, native file APIs and threads. It requires lock-free 64-bit and Boolean atomics.

```cpp
#include <safe_io/file_backend.hpp>

void prefetch(const std::filesystem::path& path) {
    std::atomic<std::size_t> received{0};
    auto on_read = [](void* context, const safe_io::Completion& c) noexcept {
        if (c.outcome == safe_io::Outcome::success) {
            static_cast<std::atomic<std::size_t>*>(context)->fetch_add(c.data.size());
        }
    };
    safe_io::SafeIoSlotTable table(32, 4096, safe_io::make_file_backend(path),
                                   on_read, &received);
    if (table.try_submit(17, 0, 4096) == safe_io::SubmitResult::accepted) {
        table.cancel_generation(17);  // The read may still succeed.
    }
    table.drain_all_before_destroy();
}
```

- Construction preallocates all slots and can throw on invalid dimensions, allocation failure or backend setup failure. A read must fit its buffer, have positive length and stay within signed 64-bit file offsets.
- `accepted` promises one completion, including inline delivery of immediate errors. `full`, `invalid` and `closed` produce no callback. Successful reads may be short or empty at EOF. A failed read carries a native error code.
- Callbacks can run concurrently and before submission returns. Consume or copy `data` during the callback. Keep the context alive through drain. Never drain or destroy the table from a callback or backend thread.
- `cancel_generation(g)` makes one bounded scan, with at most two compare-and-swap attempts per slot. It returns the number of newly claimed requests and never waits for packets. An issuing thread forwards a pending cancel after issue. Stop submitting that generation first if every read must be included. Future submissions remain eligible.
- `drain_all_before_destroy()` permanently closes admission, waits for admitted submissions, requests cancellation across all generations, waits for `inflight() == 0`, then joins backend threads. Concurrent drains share the barrier. Destruction also drains. Join external callers before destroying the object. A stalled device or callback can delay shutdown indefinitely.

## Lifetime rules

Each slot uses one atomic word with a 32-bit generation, a wrapping 27-bit reuse sequence, three state bits and two completion flags. The sequence helps detect stale packets. Safety depends on keeping the slot reserved through the final packet, even across sequence wrap.

| State | Ownership |
| --- | --- |
| Free | Available for submission |
| Armed | The issuer holds the slot while publishing a read |
| InFlight | The backend owes a packet |
| Canceling | The issuer or canceling thread holds the native record |
| Quarantined | Waiting for the packet, callback or last native call to finish |

A packet atomically claims completion once. If an issue or cancel call is still active, the callback and that call share the slot. The last holder frees it. An immediate issue failure with no queued packet produces a local completion. A custom `Backend` must deliver exactly one packet for a zero return from `issue`, deliver none for a nonzero return, and finish buffer access before calling `deliver`.

Windows uses `CreateIoCompletionPort`, overlapped `ReadFile`, per-request `CancelIoEx` and batched `GetQueuedCompletionStatusEx`. Synchronous success still queues a packet. `ERROR_NOT_FOUND` from cancellation leaves the slot reserved. POSIX workers check an atomic cancel flag around `pread`. An active syscall can finish before cancellation takes effect. Slot transitions are lock-free. System calls, callbacks and the shutdown barrier have their own timing.

## Build and verification

CMake 3.20 or newer is required. The commands use the workspace's `oss-build-slot` concurrency wrapper. For a multi-configuration Windows build, select `--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/cancel_drain_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSAFE_IO_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

All nine Linux tests passed in Release and under ASan/UBSan with leak detection. They cover slot reuse, boundaries, forced interleavings, rejected and duplicate packets, shutdown, byte parity, 131,072 mock race operations, 100,000 concurrent real-file requests and zero hot-path C++ heap allocations. Five concurrency tests also passed under ThreadSanitizer. The Windows library, tests and benchmark cross-compiled for x64. Native IOCP execution and MSVC 19.44 remain unverified.

## Release benchmark

One Linux x86-64 run with GCC 13.3 used 32 slots, 64-byte reads, 512 warmup batches and 32,768 measured batches per backend. The mock forces one success per four cancellations. Two POSIX workers read a cached temporary file.

| Backend | Requests | Cancels claimed | Aborted | Cancel + drain (ns/op) | Full cycle (Mops/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mock | 1,048,576 | 1,048,576 | 786,432 | 18.26 | 20.996 |
| POSIX file | 1,048,576 | 743,580 | 741,427 | 64.44 | 4.185 |

Latency divides the time from each batch's cancel scan through zero outstanding slots by all measured submissions. Some file reads finish before the scan. Throughput includes submission. Both measurements exclude pool construction and terminal shutdown. The separate concurrent verification reported **0 violations in 131,072 operations**. Scheduling and file cache state affect results.
