# win11-ioring-vs-iocp-expert-io

A C++20 asynchronous batch reader and direct-I/O benchmark. MIT licensed, with no third-party libraries. Requires CMake 3.20+ and a filesystem that supports the requested direct I/O.

## Build and test

Windows 11, from a Visual Studio developer shell

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
.\build\Release\bench_ioring_vs_iocp.exe --dir . --size-mb 256 --batches 10
```

Add `-DEXPERT_IO_REQUIRE_IORING=ON` when configuring to make the probe test require a successful native IoRing read. Windows tests request both backends. A separate test simulates missing IoRing exports and reads through IOCP.

Linux with GCC or Clang

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_ioring_vs_iocp --dir . --size-mb 256 --batches 10

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DEXPERT_IO_SANITIZE=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

## Using the reader

Link the CMake target `expert_io`. The default backend is IoRing on Windows and POSIX elsewhere. Choose `expert_io::Backend::iocp` explicitly to use IOCP on Windows.

```cpp
#include <expert_io/reader.hpp>
#include <array>

void read_pair(const std::filesystem::path& file) {
    expert_io::Options options;
    options.queue_depth = 2;
    options.split_chunks = 4;
    expert_io::Reader reader(file, options);
    std::array requests{expert_io::Request{0, 8388608},
                        expert_io::Request{8388608, 7340032}};
    reader.submit(requests);
    // Overlap other work here. Optionally call reader.cancel().
    for (const auto& result : reader.wait()) {
        if (result.status == expert_io::Status::complete) {
            // Consume result.data here.
        }
    }
}
```

- A single owner thread submits one batch at a time. QD counts logical reads, from 1 to 32. The reader validates the entire batch before dispatch. Requests must fit the file size at open and the configured slot size (default 10 MiB).
- Offsets, lengths and slot sizes must be multiples of 4096 bytes. Each split needs at least one sector. For 1, 2 or 4 chunks, any extra sectors go to the first chunks. Each chunk lands directly in its final position.
- The reader preallocates `queue_depth × max_read_bytes` aligned storage and fixed operation records. Results are in request order. Use their spans before the next submission or destruction. Failed, short and cancelled reads expose empty spans. Native errors are reported per result.
- Cancellation races completion. Always drain with `wait()`, even after `cancel()`. Destruction also cancels and drains. Tests check byte equality and CRC32C against buffered reads and count C++ allocations across warmed-up submit/wait cycles.

## Backends and measurements

Both Windows paths use `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`. The reader resolves the IoRing v1 ABI from KernelBase at runtime, registers the file and buffer slots, and submits reads by index. A missing export, insufficient capabilities or failed setup yields `backend = IOCP (fallback)` and a probe HRESULT. IOCP uses overlapped `ReadFile`, batched completion dequeue and `CancelIoEx`. Linux uses `O_DIRECT` and a circular queue with up to eight `pread` workers. Cancellation removes queued work and lets active calls finish.

The benchmark exclusively creates, fills, flushes and removes a temporary file in `--dir` (default system temp). `--size-mb` uses MiB, minimum 10. At each QD (1, 4, 8, 16, 32), splits and backends receive identical random 7–10 MiB requests. Peak slot storage is 320 MiB. `--quick` limits QD to 1 and 4.

Each row excludes one warmup batch. GB/s uses decimal bytes per second. Latencies are nearest-rank percentiles of whole batches from submit through wait. With the default 10 samples, p99 is the maximum. Use `--batches 100` or more for tail measurements.

`syscalls/batch*` averages counted I/O calls. Linux counts `pread` including retries. Windows uses an API-level proxy counting `SubmitIoRing` (including waits), or `ReadFile` and `GetQueuedCompletionStatusEx`. Setup and user-mode queue building and popping are excluded. Exact Windows kernel transitions require tracing.
