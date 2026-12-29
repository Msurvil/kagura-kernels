# win-dual-proc-shm-watchdog

A standalone MIT C++20 library for two trusted processes on one machine.
The `shmipc` target uses the standard library and native OS facilities.
Both processes must use matching layouts and lock-free 32-bit and 64-bit
atomics in coherent shared memory.

## Using a pair

Link to `shmipc` and include `<shmipc/endpoint.hpp>`. Construct the parent
first, then start the child with the same name. Names accept 1–128 ASCII
letters, digits, underscores or hyphens. Setup throws on invalid settings,
name conflicts, missing mappings or duplicate attachment.

```cpp
#include <shmipc/endpoint.hpp>
#include <array>

// Call once per process, with the appropriate role.
shmipc::Status exchange(shmipc::Role role) {
    using namespace std::chrono_literals;
    using shmipc::Status;
    shmipc::Endpoint ep("sample_pair", role);
    std::array<std::byte, 8> bytes{std::byte{42}};
    shmipc::MessageInfo info;
    if (role == shmipc::Role::Parent) {
        auto status = ep.send(bytes, 5s);
        if (status != Status::Ok) return status;
        return ep.receive(bytes, info, 1s);
    }
    auto status = ep.receive(bytes, info, 5s);
    if (status != Status::Ok) return status;
    return ep.send(std::span(bytes).first(info.size), 1s);
}
```

Each endpoint supports one sender and one receiver concurrently. Join those
threads before destroying it. Each direction has 1,024 slots for messages of
0–256 bytes. Separate 64-byte cache lines hold the head and tail. Release
stores publish completed writes and reads, and acquire loads guard access to
each slot. Sequence numbers start at 1 in each direction and wrap modulo 2⁶⁴.

- `try_send` and `try_receive` return immediately, including on `NotReady`,
  `Full` or `Empty`. Oversized writes return `PayloadTooLarge`.
- `BufferTooSmall` preserves the queued message and reports its size and
  sequence in `MessageInfo`. Retry with enough space.
- `send`, `receive` and `wait_ready` spin briefly, then periodically yield.
  A caller-supplied deadline in milliseconds returns `TimedOut` without closing
  the connection. By default they wait for progress or disconnection.
  The message path allocates no heap memory. Setup allocates the endpoint
  implementation and starts a monitor thread.

## Failure and cleanup

`state()` follows `Init → Ready → Alive → PeerDead → Drained` on a connected
survivor. `peer()` exposes the remote PID, heartbeat counter and state. Each
monitor advances its own counter and checks the remote process every 2 ms by
default. OS exit, peer shutdown or 250 ms without heartbeat progress triggers
disconnection. Startup allows 5 seconds for attachment. Adjust these intervals
with `WatchdogOptions`, allowing for scheduler delays. For a stalled application
whose monitor still runs, use a finite operation timeout.

After detection, sends return `PeerDisconnected`. Receives drain published
messages before returning `PeerDisconnected` on the first empty read. A
successful send confirms publication only. Start a fresh pair to reconnect.

Windows releases the session-local mapping when all handles and views close.
On Linux the first endpoint to shut down or detect disconnection unlinks the
owner-only shared memory name. If both processes are killed before cleanup,
or the creator dies before attachment, a Linux name can remain. Use unique
names for independent sessions.

## Build and verify

Use CMake 3.20 or later. The commands below use this workspace's build-slot
wrapper. Outside this workspace omit the `oss-build-slot` prefix. With a
multi-configuration Windows generator, select Release with `--config Release`
for the build and `-C Release` for CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/shm_watchdog_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSHMIPC_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Nine tests cover rollover and bounds, reference-queue and floating-point bit
parity, name reuse, heartbeat expiry, four-thread duplex traffic, allocation
counting, process ordering and abrupt death in both directions. In the Linux
Release run, parent termination through the blocked child's send and report
took 4.948 ms. An empty receive returned in 21.208 ms including an intentional
20 ms delay before child exit. Both tests set the heartbeat timeout to 10 s
to exercise OS detection.

## Two-process measurements

Three consecutive unpinned runs on Linux x86-64 with four logical CPUs and a
GCC 13 Release build. Each run warms up with 10,000 round trips, measures
100,000 echoes of 32 bytes using the steady clock, then streams 1,000,000
messages of 256 bytes. Throughput includes the final receiver acknowledgement
and counts only one-way payload bytes, with 1 MB equal to 1,000,000 bytes.

| Trial | RTT p50 | RTT p99 | Payload MB/s |
| --- | ---: | ---: | ---: |
| 1 | 160 ns | 200 ns | 816.89 |
| 2 | 160 ns | 210 ns | 649.13 |
| 3 | 160 ns | 1,280 ns | 3,398.52 |

CPU placement and competing work can change these results substantially.
