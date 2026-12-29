# win-nvme-prefetch-cancel-gen

A standalone MIT C++20 library for asynchronous file prefetch on Windows and POSIX.
A layer or step change invalidates earlier requests immediately. The caller never
waits for canceled reads to finish. The library uses the standard library and
native OS APIs, with no third-party dependencies.

## Using the library

Link the CMake target `cancel_gen::cancel_gen`. The target requires lock-free
32-bit and 64-bit atomics. Construct one pool per open file.

```cpp
#include <cancel_gen/prefetch.hpp>
#include <array>

using namespace cancel_gen;

// Keep this pool alive across layer changes.
struct LayerReader {
    Prefetcher io{{32, 65536, 10}, "weights.bin"};
    std::array<std::byte, 4096> data{};
    Completion result{};

    Submit next_layer(std::uint32_t layer, std::uint64_t step, std::uint64_t offset) {
        io.advance_generation(step);
        return io.submit({layer, step, offset, 4096});
    }

    // Call from the work loop. On success consume the first result.bytes bytes.
    Receive poll() { return io.try_receive(data, result); }
};
```

- `submit` takes a layer ID, generation, byte offset and length. It rejects a
  mismatched generation, zero or oversized length, or a range outside signed
  64-bit offsets. A full pool returns `Submit::full`, including when every slot
  is quarantined. An optional `Ticket*` receives a slot index and reuse sequence.
- `try_receive` returns `empty`, `ready` or `too_short`. A short destination retains
  the completion and reports the required length. EOF can produce zero bytes.
  A nonzero `error` reports a native read error. Open failures throw
  `std::system_error`. Invalid pool dimensions throw `std::invalid_argument`.
- Calls are thread-safe. The generation check under the pool mutex determines
  delivery order relative to a concurrent advance. A consumer that continues
  processing across step changes can check the returned generation again.
  Stop calling the pool before destruction. Destruction cancels and drains
  outstanding file I/O before freeing storage and can wait for the OS.

## Cancellation and lifetime

`advance_generation` accepts only strictly increasing values, without wraparound.
It updates the lock-free `epoch_gen` and signals a coalesced wakeup. Its cost is
O(1) in pool size. Concurrent writers may retry the atomic update. The call
never takes the pool mutex, walks slots, or waits for a completion. A background
dispatcher handles the work proportional to the number of stale slots.

Slots move from Idle to Submitted, then to Completed or Canceling, then to
Reclaimed. Queued work can be reclaimed before issue. A circular quarantine
keeps each issued buffer pinned until its own completion drains. Completion
order is unrestricted. An older pending read cannot hold up a newer retirement.

- Windows uses overlapped `ReadFile` and an I/O completion port. The dispatcher
  calls `CancelIoEx` for each stale outstanding read. `ERROR_NOT_FOUND` leaves
  the slot pinned. The completion packet decides between an abort
  (`ERROR_OPERATION_ABORTED`) and a late result. Even synchronous successes
  retain their `OVERLAPPED` until the packet arrives.
- POSIX uses two readers that check the epoch and atomic cancel flag between
  64 KiB `pread` calls. An executing syscall may finish before the reader posts
  its result for asynchronous draining.
- `cancel_gen/mock.hpp` provides `Mock(config, source)` with the same API on
  `mock.io`. Keep the source span alive and unchanged. Drive `dispatch()`,
  `post(ticket, outcome, partial_bytes)` and `drain(limit)` manually to control
  issue, completion races and buffer release. Automatic outcomes honor cancellation.

## Verification

The eight CTests cover lifecycle, delayed and duplicate completions, range limits,
seeded parity, hot-path C++ allocations, generation churn, native file parity
and concurrent callers. One test holds a canceled request across 10,000 advances.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/cancel_gen_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DCANCEL_GEN_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

`oss-build-slot` is the workspace build scheduler. Outside this workspace omit
that prefix. For multi-configuration Windows builds use `--config Release` on
the build and `-C Release` on CTest. The combined sanitizer option is for POSIX.

## Measured results

One Linux GCC 13 Release run with the default benchmark settings gave the
following results. Latencies include clock overhead. The file run reads a
freshly written 524,367-byte file through the page cache. Its results
depend on scheduling and cache state and do not measure physical NVMe traffic.

| Workload | Submitted | Requests/s | Advance p50 | Advance p99 | Stale bytes saved |
|---|---:|---:|---:|---:|---:|
| Manual mock | 660,000 | 12,524,203 | 30 ns | 30 ns | 84.375% |
| Native file | 80,000 | 51,137 | 30 ns | 870 ns | 55.944% |

The mock runs 20,000 rounds of 32 stale 4 KiB requests and one useful read.
Time from advance through cancellation dispatch for 28 issued slots was
**140 ns p50 and 160 ns p99**, excluding completion draining. The file workload
advances every 16 requests of 64 KiB for 5,000 rounds. All 32 mock slots and
64 file slots were recovered. Both workloads also passed under ASan and UBSan.

`statistics()` counts accepted submissions and five disjoint terminal outcomes.
`completed_useful` and `failed` count delivered results. `canceled_before_start`
counts stale queued requests, `canceled_in_flight` counts confirmed aborts and
`late_completions_discarded` counts other stale results, including unconsumed
ready reads. `wasted_bytes_saved` adds skipped lengths and the untransferred
part of aborted reads. The percentage divides that sum by all stale requested
bytes. Late completions receive no savings credit.
