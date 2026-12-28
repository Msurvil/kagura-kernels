# win-shm-ring-ipc

A lock-free C++20 single-producer, single-consumer ring for inference requests and streamed output. Use one ring per direction. The library uses Linux POSIX shared memory or Windows page-file-backed mappings, with no third-party dependencies. [MIT licensed](LICENSE).

## Build and test

Use CMake 3.20+ with a C++20 compiler. Link the CMake target `win_shm_ring::win_shm_ring`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/bench_shm_ring

# Linux with GCC or Clang
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSHM_RING_SANITIZE=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-asan --output-on-failure
```

For Visual Studio, configure with `cmake -S . -B build -A x64`, build with `cmake --build build --config Release -j2`, then run `ctest --test-dir build -C Release --output-on-failure` and `.\build\Release\bench_shm_ring.exe`.

CTest covers layout and attach validation, wraparound, backpressure, batches, frames, cancellation, shutdown, and 1,000,000 CRC32-checked messages between two threads. On Linux a forked child reopens two named rings and runs 10,000 round trips.

## Usage

This example opens both views in one process. For IPC, run the reader side in the other process after `create` returns. Keep each mapping alive for its endpoints.

```cpp
#include <win_shm_ring/shm_ring.hpp>
#include <array>
#include <cstring>
#include <string_view>

int main() {
    using namespace win_shm_ring;
    using namespace std::chrono_literals;

    auto owner = ShmRegion::create("inference_output", {1024, 64, Mode::framed});
    ShmRingProducer writer(owner);
    constexpr std::string_view text = "hello";
    auto payload = std::as_bytes(std::span{text.data(), text.size()});
    if (!writer.wait_push(payload, 1s)) return 1;
    writer.close();

    auto peer = ShmRegion::open("inference_output");
    ShmRingConsumer reader(peer);
    std::array<std::byte, 256> buffer{};
    auto result = reader.wait_pop(buffer, 1s);
    if (!result || result.count != text.size()) return 2;
    return std::memcmp(buffer.data(), text.data(), result.count) == 0 ? 0 : 3;
}
```

- **Fixed mode** is the default. `try_push` and `try_pop` require exactly one slot. Batch calls `try_push_batch` and `try_pop_batch` take contiguous whole slots and return the number transferred, which may be partial.
- **Framed mode** uses a native-endian 32-bit byte length followed by payload and unused space up to the next slot. `try_push_frame` publishes a whole frame or nothing, even across wrap. `try_pop_frame` returns payload bytes in `count`. On `buffer_too_small`, `count` gives the required size and the frame stays queued. Empty frames are valid.
- **Waiting** uses `wait_push` or `wait_pop` in either mode. Pass a timeout and an optional `std::stop_token`. After 64 spins the caller yields between attempts. Nonblocking calls report `full` or `empty` immediately.
- **Shutdown** is explicit. The producer calls `close()` and the consumer drains pending messages before receiving `closed`. Either side can call `fail(code)` to signal a terminal error. Use timeouts to handle a peer that exits unexpectedly.

Named creation is exclusive. Names accept 1–240 ASCII letters, digits, underscores or hyphens, with an optional leading slash. The Linux creator unlinks on destruction. Windows uses the local session namespace and releases the mapping after the last view and handle close. Use `ShmRegion::anonymous(config)` for unnamed shared storage. Setup throws on OS errors, invalid configuration or incompatible headers.

## Shared layout · ABI v1

```text
Byte offset   Contents                                   Size
  0           magic, version, capacity, slot_size,
              mode, reserved, region_bytes, padding       64 B
 64           head (producer, atomic uint64) + padding    64 B
128           tail (consumer, atomic uint64) + padding    64 B
192           closed, error (atomic uint32) + padding     64 B
256           slot 0 ... slot N-1                        N × slot_size
```

Capacity is a power of two. Slots are at least one byte in fixed mode and four bytes in framed mode. The largest payload is `min(UINT32_MAX, N × slot_size - 4)` bytes in framed mode. Unsigned slot counters wrap modulo 2⁶⁴. Each endpoint caches the remote counter and refreshes it with an acquire load when needed. A release store to head publishes writes. A release store to tail permits reuse after reads.

Use trusted peers with matching endianness and ABI on systems with coherent, address-independent lock-free 32- and 64-bit atomics. ISO C++ alone does not guarantee inter-process atomic behavior. Never resize a live mapping or allow a second writer or reader on the same ring.

## Measurements

One Linux x86-64 VM run on an AMD Ryzen 7 5800X, GCC 13.3, Release `-O3`. Two unpinned threads used anonymous 1,024-slot rings, single-message operations and busy polling. After 10,000 warmups per measurement, throughput counted 1,000,000 one-way payloads. Latencies are percentiles of 100,000 timed ping-pong round trips divided by two, including clock overhead. Scheduling and cache placement affect results.

| Payload | M msgs/s | GB/s | p50 ns | p95 ns | p99 ns |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B | 108.32 | 6.93 | 70 | 100 | 100 |
| 256 B | 34.68 | 8.88 | 100 | 115 | 120 |
| 4 KiB | 3.91 | 16.03 | 225 | 245 | 280 |
