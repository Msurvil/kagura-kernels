# win-iocp-ioring-dual-lane-nvme

A dependency-free C++20 direct-I/O block reader for Windows and Linux, released under the [MIT license](LICENSE). Demand and prefetch each have a file handle, bounded queue, poller and request pool. They share no reader locks. Device bandwidth and filesystem scheduling can still affect both lanes.

| Backend | Behavior |
| --- | --- |
| `Backend::IOCP` | Windows default. Overlapped, unbuffered reads on separate completion ports. |
| `Backend::IoRing` | Windows 11. Resolves the API from `kernelbase.dll`, probes capabilities and registers one buffer region per ring. Both lanes fall back to IOCP if the SDK, APIs, operations or registration are unavailable. |
| `Backend::PosixFallback` | Linux always uses `O_DIRECT` and a pool of `pread` workers per lane, one per queue slot. |

Use `reader.backend()` to check the actual selection. Windows requests low I/O priority for the prefetch handle and leaves demand at normal priority. Drivers may ignore the hint. Use a filesystem supporting direct I/O and 4 KiB transfers.

## Build and test

Use CMake 3.20+, GCC or Clang on Linux, or MSVC with a Windows 11 SDK for IoRing. These commands work with Ninja, including in a Visual Studio developer shell.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_dual_lane_nvme --size-mb 256 --dir .
```

For ASan and UBSan on Linux, repeat with a separate build directory and sanitizers enabled.

```sh
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DNVME_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

CTest runs 15 cases per backend, including CRC32C, early callbacks, bounded submission, cancellation, buffer reuse, allocation counting and a stalled prefetch poller. Windows also checks fallback and skips native-only cases when IoRing is unavailable.

## Using the reader

Link the CMake target `nvme::reader`. Set `BUILD_TESTING=OFF` and `NVME_BUILD_BENCHMARK=OFF` for a library-only build.

```cpp
#include <nvme/reader.hpp>

struct Sink final : nvme::Handler {
    nvme::Result result{};
    void on_chunk(std::uint64_t, std::uint32_t, std::uint64_t,
                  std::uint32_t, std::byte*) noexcept override {
        // Enqueue downstream work for this chunk here.
    }
    void on_done(std::uint64_t, nvme::Result r) noexcept override { result = r; }
};

bool read_expert(const char* path) {
    using namespace nvme;
    constexpr std::size_t size = 8 * 1024 * 1024;
    AlignedBuffer foreground(size), background(size);
    Sink demand, prefetch;
    Options options;
    options.backend = Backend::IoRing;
    Reader reader(path, foreground.span(), background.span(), options);
    Request ahead{2, size, background.span(), &prefetch, reader.prefetch_generation()};
    if (reader.submit(Lane::Prefetch, ahead) != Submit::accepted) return false;
    if (reader.submit(Lane::Demand, {1, 0, foreground.span(), &demand}) != Submit::accepted)
        return false;
    reader.wait_idle(Lane::Demand);
    reader.cancel_prefetch();
    reader.wait_idle(Lane::Prefetch);
    return demand.result.status == Status::success;
}
```

- Supply two disjoint regions, each under 4 GiB, for the reader's lifetime. Addresses, file offsets, nonzero lengths and `chunk_size` must be multiples of 4096. Give each in-flight request an exclusive subspan of its lane's region. Pinned application buffers are supported.
- Defaults are 512 KiB chunks, queue depth 16 (range 1–256) and 64 accepted requests per lane. Construction allocates all request and chunk slots. Thread-safe `submit` returns `accepted`, `full`, `invalid` or `stale`. Rejections receive no callbacks.
- `on_chunk(id, index, absolute_file_offset, bytes, data)` runs immediately in completion order. Indices start at zero and can arrive out of order. Each lane serializes its callbacks. Keep them short and never wait on or destroy the reader from a callback.
- Keep the handler alive through the single `on_done` for each accepted request. It reports success, cancellation, short read or I/O error after all issued reads drain. Retain buffers until downstream consumers such as asynchronous H2D copies also finish.
- `cancel_prefetch()` advances the generation immediately. The poller drops stale queued work, suppresses stale callbacks and requests cancellation via `CancelIoEx` or `BuildIoRingCancelRequest`. A running `pread` or already dispatched callback may finish. Destruction cancels prefetch, drains demand and joins the threads.

## Benchmark

The benchmark creates and cleans up a temporary file in the system temp directory or `--dir`. Each backend serves 32 identical bursts. One 8 MiB prefetch (capped at file size) and four 64 KiB demand reads arrive together. The synchronous baseline serves them FIFO. Demand P50/P99 measure arrival to completion across 128 samples. GB/s counts successful bytes from both lanes over wall time, excluding setup. Eight separate first-chunk cancellations measure mean API return time and time to terminal notification in microseconds. Unsupported backends are identified in the output.
