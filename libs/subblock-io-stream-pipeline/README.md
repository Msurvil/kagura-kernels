# subblock-io-stream-pipeline

A C++20 library that streams completed file slices into a second processing stage. It defaults to 512 KiB chunks and queue depth (QD) 16. It uses only the standard library and native OS APIs. [MIT licensed](LICENSE).

## Build and test

Use CMake 3.20+ and a C++20 compiler. The library target is `subblock`.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1 --config Release
ctest --test-dir build-release -j1 -C Release --output-on-failure
./build-release/bench_stream_pipeline
```

With a Visual Studio generator, run `build-release/Release/bench_stream_pipeline.exe`. For GCC or Clang on Linux, run a separate sanitizer build.

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DSUBBLOCK_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Stream a span

```cpp
#include "subblock/file_engine.hpp"
#include <array>

// Supplied by the consumer. Queue the copy and return promptly.
void enqueue_copy(std::size_t dst_offset, std::span<const std::byte> bytes) noexcept;

subblock::Result load(subblock::FileEngine& file, subblock::StreamPipeline& pipeline,
                      std::span<std::byte> dst, std::stop_token stop = {}) {
    std::array requests{subblock::Request{42, 37, dst, stop}}; // ID 42, file byte 37
    pipeline.run(file, requests, [](subblock::ChunkEvent event) noexcept {
        enqueue_copy(event.dst_offset, event.bytes);
    }, subblock::Order::eager);
    return requests.front().result;
}
```

Construct `FileEngine{"tensor.bin", 12}` and `StreamPipeline{SubblockPlanner{512 * 1024, 12}}` once and reuse them. POSIX uses a bounded `pread` worker pool. Windows uses overlapped `ReadFile` and IOCP. Each run submits round-robin across requests, capped at the smaller of planner depth and engine capacity. One caller drives each pipeline and engine at a time.

- **Planning.** Use unique request IDs and disjoint destinations. Each request produces `ceil(size / chunk_bytes)` logical slices. Chunk sizes must be positive multiples of 4 KiB. Physical offsets, lengths and buffer addresses are 4 KiB aligned. Unaligned file spans can reread a boundary sector. The final read may omit padding at EOF if all logical bytes arrived.
- **Storage.** Full aligned slices go straight into the destination. Other reads use preallocated scratch space of `QD × (chunk_bytes + 4096)` bytes. Planning, submission, reordering and dispatch allocate nothing after setup. The allocation test counts C++ allocations across threads, including aligned allocations.
- **Delivery.** The caller runs each `noexcept` callback with `logical_req_id`, `chunk_idx`, `dst_offset`, `byte_len` and a read-only span into the destination. Eager mode publishes each completion immediately. `Order::in_order` stores completed bytes in place and flushes each request's contiguous prefix as soon as a gap closes. Keep destinations alive and unchanged through all downstream work. A blocking callback delays dispatch and refills.
- **Failure and cancellation.** Request stop through a `std::stop_source`. The pipeline checks between submissions, completions and ordered callbacks. It suppresses further events for a stopped or failed request and drains accepted reads, which may still write to the destination. Other requests continue. Only published bytes are ready. `run` returns true if all requests succeeded. Inspect each `result` for status, delivered counts, failed chunk and native I/O error. Setup errors throw.

## Batch-wait versus streaming

Measured with the deterministic simulator in the GCC 13.3 `-O3` Release build. These are virtual device times. The benchmark runs 1,000 paired trials per row pair, checks identical read times, and uses one full H2D copy after the last read or one copy per eager callback.

| MiB | QD | Policy | p50 ms | p95 ms | p99 ms | Overlap | GB/s |
|---:|---:|:---|---:|---:|---:|---:|---:|
| 6.6 | 12 | Batch-wait | 1.674 | 2.206 | 2.318 | 0.00% | 3.970 |
| 6.6 | 12 | Streaming | 1.139 | 1.672 | 1.783 | 92.90% | 5.731 |
| 6.6 | 16 | Batch-wait | 1.672 | 2.183 | 2.246 | 0.00% | 3.984 |
| 6.6 | 16 | Streaming | 1.139 | 1.650 | 1.713 | 92.54% | 5.749 |
| 28 | 12 | Batch-wait | 6.748 | 7.031 | 7.372 | 0.00% | 4.330 |
| 28 | 12 | Streaming | 4.346 | 4.628 | 4.969 | 98.21% | 6.706 |
| 28 | 16 | Batch-wait | 6.744 | 6.792 | 7.062 | 0.00% | 4.344 |
| 28 | 16 | Streaming | 4.341 | 4.389 | 4.659 | 98.21% | 6.742 |

`SimConfig` models concurrent read preparation (90 µs plus up to 220 µs jitter, 1% chance of a 1.3 ms stall), a shared 7 GB/s NVMe link and a separate serial 12 GB/s H2D link with 3 µs setup per copy. Seeds 1–1,000 use integer nanoseconds. CPU work and OS scheduling are excluded. Latencies use nearest-rank percentiles through the final transfer. Mean overlap is the per-trial fraction `(read elapsed + transfer busy − total elapsed) / min(read elapsed, transfer busy)`. Throughput is total logical bytes divided by total elapsed nanoseconds.
