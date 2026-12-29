# win-nvme-subblock-h2d-pipe

A standalone MIT C++20 library for streaming tensor or expert data from storage to a copy callback. Each successful read can start a transfer while later reads are still in flight. The caller supplies any device runtime and handles any required host memory registration.

## Read a slice

Link the CMake target `nvme_pipe::nvme_pipe`. This example copies 8 MiB starting 73 bytes into a file.

```cpp
#include <nvme_pipe/pipeline.hpp>
#include <cstring>
#include <vector>

int main() {
    using namespace nvme_pipe;
    std::vector<std::byte> output(8 * 1024 * 1024);
    StreamingOverlapPipeline pipeline(std::filesystem::path{"weights.bin"});
    auto copy = [](void* dst, const StageView& view, StageCompletion) {
        auto* target = static_cast<std::byte*>(dst) + view.block.request_offset;
        std::memcpy(target, view.bytes.data(), view.bytes.size());
        return StageResult::complete;
    };
    auto id = pipeline.try_submit(73, output.size(), copy, output.data());
    if (id == invalid_request) return 1;
    return pipeline.wait_request(id).status == Status::ok ? 0 : 2;
}
```

## Scheduling and ownership

- `SubblockSplitter(offset, length, chunk_size)` covers `[offset, offset + length)`. Each `next` yields a 4 KiB aligned read and the exact slice within it. Chunks default to 512 KiB and accept any whole-sector size from 64 KiB through 2 MiB. Empty requests complete immediately. Invalid configuration and overflowing ranges throw.
- A pipeline owns `queue_depth * chunk_size` bytes of sector-aligned host buffers. Depth defaults to 16 and ranges from 8 through 24. Fixed rings and lazy round-robin splitting bound storage and staging together. There are no library heap allocations on the normal submit, dispatch, completion or wait paths after construction.
- Up to 64 parent requests can be outstanding, including completed requests awaiting collection. When full, `try_submit` returns `invalid_request`. Use one consuming `wait_request` per accepted ID. It releases the parent slot after every block retires. `ready(id)` polls without consuming. An unknown, consumed or already claimed ID gives `Status::invalid_id` on wait.
- One dispatcher invokes callbacks in storage completion order, outside the scheduler lock. A callback can start before submission returns. Keep the context alive through the wait. Use `view.block.request_offset` for placement and `view.bytes` for the exact payload. Avoid blocking the dispatcher on other requests or destroying the pipeline inside a callback.
- For asynchronous DMA, copy the view and completion token by value, launch the transfer and return `StageResult::deferred`. Call `token.finish(success)` once the device has stopped reading the buffer. A signal before callback return is safe. Duplicate or stale signals return false while the pipeline lives. Destruction drains work, so a missing signal will stall both the wait and shutdown. Never use tokens after destruction.
- A short read is valid when only sector padding is missing. Failed reads skip staging. A failed callback, exception or negative completion produces `stage_error`. Other blocks continue. The result reports the first observed failure, any native read error code, total blocks and successfully staged blocks.

## Readers

A file path selects a buffered file handle with overlapped reads and an IOCP collector on Windows, or a pool of `pread` workers on Linux. File ranges must fit signed 64-bit offsets.

For repeatable tests, pass `MemorySource{bytes, {lanes, per_read, first_extra}}` instead. Keep the bytes immutable and alive through destruction. Each read takes the earliest available lane, with added latency on block zero of each parent. The worker orders pending reads by modeled deadline and breaks ties by issue order. Delays are in microseconds from zero through one hour, with 1–24 lanes. Wall-clock timing depends on host scheduling.

## Build and verify

The workspace uses `oss-build-slot` to limit concurrent builds. Outside this workspace the prefix can be omitted. The library needs only the platform APIs and C++20 standard library.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/overlap_pipe_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DNVME_PIPE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration Windows builds, select `--config Release` on the build and `-C Release` on CTest. All eight tests passed on Linux with GCC Release and Clang ASan + UBSan. They cover sector boundaries, capacity, deterministic reordering, deferred transfers, file parity, concurrent parents, failures and a process-wide C++ allocation counter. The Windows library, tests and benchmark were cross-compiled. Native Windows execution and MSVC 19.44 remain unverified.

## Measured overlap

The Linux Release benchmark alternated modes for 120 measured 8 MiB requests per mode after four warmups each. Both used QD 16, 512 KiB blocks, one modeled read lane at 350 µs per block, and a host copy plus 210 µs delay per stage. Bulk held all 16 buffers before starting copies. Each output was verified byte for byte outside the timed interval.

| Mode | First read | First copy starts | First block staged | Mean request | p50 | p99 | Total makespan | GiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bulk | 0.454 | 5.722 | 6.031 | 10.737 | 10.625 | 12.961 | 1288.465 | 0.728 |
| Streaming | 0.457 | 0.457 | 0.763 | 6.057 | 6.017 | 8.263 | 726.850 | 1.290 |

All times are milliseconds from submission. First-event times are means. Request latencies end at the completion barrier, percentiles use nearest rank and makespan sums the timed requests. Bulk divided by streaming gave **1.773× speedup** in this model. Actual NVMe and GPU performance requires measurement on the target hardware.
