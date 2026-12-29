# win-iocp-split-reap-queue

A C++20 asynchronous read queue for demand reads and prefetch. Each lane owns
its slot pool, completion queue and synchronization. A thread can wait for
background completions while another polls or waits for foreground data.
There is no global reaper lock. The library uses only C++20 and OS APIs.
[MIT license](LICENSE).

## Using the engine

Link `split_reap::split_reap` and include `<split_reap/engine.hpp>`.
The two depths below allow eight foreground and four background requests.

```cpp
#include <split_reap/engine.hpp>
#include <array>

int main() {
    using namespace split_reap;
    using namespace std::chrono_literals;

    std::array<std::byte, 4096> demand{}, next{};
    SplitReapIoEngine io("data.bin", {8, 4});
    auto bg = io.submit(Lane::Background, 4096, next);
    auto fg = io.submit(Lane::Foreground, 0, demand);
    if (!fg || !bg) return 1;

    auto read = io.reap_foreground(100ms);
    if (!read || read->token != fg.token || read->error) return 1;
    // The first read->bytes bytes of demand are ready.
    auto prefetch = io.reap_background(1s);
    return prefetch && prefetch->token == bg.token && !prefetch->error ? 0 : 1;
}
```

- An accepted read gets an `IoToken` containing its lane and a nonzero sequence.
  Multiple producers and consumers can use a lane. Match completions by token,
  since native reads can finish out of order.
- Each depth must be 1 through 65,536. The defaults are 32 and 8. A slot stays
  occupied until reaped, including time spent waiting in the completion queue.
  `QueueFull` and `InvalidRequest` return immediately without queuing a packet.
  Read sizes must be 1 through `max_read_size` (0x7fff0000) bytes and the
  exclusive end offset must fit in a signed 64-bit integer.
- Both reap methods poll by default. A positive timeout waits up to the given
  number of milliseconds, capped at 4,294,967,294. An empty optional leaves the
  request outstanding. EOF is a successful zero-byte read. A short read writes
  only the returned byte count. Check `error` for an I/O failure.
- Keep each destination alive and exclusively available until its completion
  is reaped or the engine is destroyed. Stop client threads before destruction.
  Shutdown waits for active buffer access to end and discards unreaped results.
- Construction allocates the pools and can throw for invalid depths or OS
  failures. Normal submission and reaping use no heap allocations. A failure
  of the Windows port itself raises `std::system_error`.

## Backends and isolation

Windows uses two independent file objects for the same file via `CreateFileW`
and `ReOpenFile`. Each has its own IOCP. Slots contain reusable `OVERLAPPED`
blocks for `ReadFile`. Each reaper calls `GetQueuedCompletionStatusEx` on its
own port. Shutdown cancels and drains outstanding operations.

POSIX uses a dedicated `pread` worker and two intrusive FIFOs per lane for
pending and completed reads. Positional reads share a file descriptor safely.
For repeatable tests, construct with `SimulatedDevice{storage}` in place of a
path. Each worker copies from the borrowed, immutable byte span in FIFO order.
The optional `before_read` hook can stall a worker or return an error. Keep the
storage and hook context alive through shutdown.

The isolation test completes 1,024 foreground reads while a background reaper
waits on a deliberately stalled, full queue. It also compares idle and loaded
foreground p99 while recycling four 4 MiB reads on the simulator and a real
file. CPU scheduling, memory bandwidth and the physical device remain shared.

## Build and test

Use CMake 3.20+ with GCC, Clang or MSVC 19.44. The verification host uses the
`oss-build-slot` command prefix for scheduling. Omit it on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/split_reap_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DSPLIT_REAP_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

With a multi-configuration Windows build the benchmark is
`build-rel/Release/split_reap_bench.exe`. Turn off `BUILD_TESTING` and
`SPLIT_REAP_BENCHMARK` for a library-only build.

## Mixed-load benchmark

One Linux x86-64 Release run with GCC 13.3 used the in-memory simulator.
Both configurations use the same two workers and slot pools. The shared case
has one FIFO and one reaper. The split engine has a reaper per lane. Each run
issues 30,000 foreground 4 KiB reads at depth one while keeping four 2 MiB
prefetches outstanding. The scan case verifies a checksum over one byte per
64 bytes on every background completion.

| Background work | Queues | Foreground p50 (µs) | Foreground p99 (µs) | Aggregate MB/s |
|---|---|---:|---:|---:|
| None | Shared | 17.35 | 29.65 | 43,296.7 |
| None | Split | 17.37 | 28.75 | 43,512.4 |
| Checksum | Shared | 35.96 | 57.85 | 47,716.6 |
| Checksum | Split | 8.43 | 20.52 | 43,721.9 |

Latency spans submission through reaping. Throughput counts completed bytes
from both lanes, including the final drain, in decimal MB/s. With checksum
work, foreground p99 fell by 65% and aggregate throughput fell by 8%. These
measurements reflect memory copies and thread scheduling on this host.
