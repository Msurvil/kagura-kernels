# wddm-pinned-staging-ring-dma

A standalone MIT C++20 staging ring for segmented host-to-device transfers over PCIe, targeting Gen4 x16 and CUDA `sm_86`. The CPU simulator and synchronous reference need only the standard library. The optional CUDA backend uses the CUDA runtime and works with a caller-owned device allocation. Link speed and scheduling depend on the hardware and driver.

## Build and test

Use CMake 3.24+, GCC or Clang on Linux, or MSVC 19.44 on Windows. The commands use this workspace's `oss-build-slot` build semaphore. Use a single-configuration generator such as Ninja or add `--config Release` to the build and `-C Release` to CTest for Visual Studio.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_cpu
```

CMake probes for NVCC by default. CUDA 12+ with C++20 support adds `wddm::cuda`, `test_cuda` and `bench_cuda`. CTest runs the GPU parity, graph, kernel resource and benchmark cases automatically. They return skip code 77 without a compatible device or driver. Use `-DENABLE_CUDA=OFF` for CPU-only builds.

```sh
oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

## Use

Link `wddm::ring` with CMake's `add_subdirectory`. Offsets and lengths are in bytes.

```cpp
#include <wddm/staging_ring.hpp>
#include <array>
#include <vector>

int main() {
    constexpr std::size_t n = 64 * 1024;
    std::array<std::byte, n> a{std::byte{1}}, b{std::byte{2}};
    std::vector<std::byte> dst(2 * n);
    wddm::HostRing ring(dst, {.slots = 2, .slot_bytes = 2 * n});
    const wddm::Chunk chunks[]{{b, 0}, {a, n}};
    auto fence = ring.submit(chunks);
    ring.wait(fence);
    return dst[0] == b[0] && dst[n] == a[0] && ring.statistics().copies == 1 ? 0 : 1;
}
```

For H2D, link `wddm::cuda`, include `<wddm/cuda_ring.hpp>` and construct `wddm::CudaRing ring(device_ptr, bytes, config)`. Keep the same CUDA device current. Finish earlier work on the destination before submitting and wait on the returned fence before consuming the result elsewhere.

- **Packing.** Each slot starts on a 4 KiB boundary. Its stride is rounded up and its payload limit remains `slot_bytes`. Chunks pack without padding. Adjacent destination ranges in submission order merge within a slot. Gaps and overlaps retain their order, with later writes winning. Set `coalesce = false` to issue each fragment separately.
- **Capacity.** `submit` validates the entire batch, splits at byte or `max_segments` limits, and waits for space as needed. `try_submit` accepts a single slot, returning `std::nullopt` on pressure or throwing `std::length_error` for an oversized batch. Invalid destination ranges throw `std::out_of_range`. Empty batches return the latest fence.
- **Ownership.** Serialize access to a ring. Sources may be reused on return and must be disjoint from the destination and staging storage. Keep the destination alive through ring destruction. Call `drain()` explicitly to observe asynchronous errors.
- **Reuse.** A fence covers all earlier slots. Only the oldest outstanding slot can block reuse. Its bytes and descriptors stay untouched until completion. `ready` polls, `wait` completes through a fence and `drain` finishes the queue. The simulator delays copying until a wait or reclamation. CUDA records a per-slot event after all copies on one private nonblocking stream. Submission or completion errors disable further use.
- **CUDA Graphs.** Call `ring.capture(chunks)` once with a nonempty single-slot pattern. It drains the ring and captures the asynchronous copies once per pinned slot. Subsequent submissions with the same packed offsets and lengths replay with fresh input. Other layouts use direct copies. Host packing, polling and event recording stay outside capture.

## Verification and measurements

The host stress test checked **50,000 submissions, 318,621,525 bytes and zero mismatches** against `reference_copy`. It mutates source data immediately and checks every destination range and gap before reuse. The hot-path audit counted zero C++ allocations across 10,000 cycles. Construction, capture, exceptions and CUDA driver internals are outside that audit.

Measured CPU simulation on a Ryzen 7 5800X Linux VM, GCC 13.3 Release, three slots. Values in each pair are **uncoalesced / coalesced**.

| Batch | Copies | GB/s | Pipeline µs/batch | Single-batch latency µs |
|---|---:|---:|---:|---:|
| 256 × 512 B | 256 / 1 | 26.05 / 27.01 | 5.03 / 4.85 | 5.18 / 4.79 |
| 32 × 64 KiB | 32 / 1 | 25.81 / 26.20 | 81.24 / 80.05 | 80.83 / 77.53 |
| 8 × 512 KiB | 8 / 1 | 23.64 / 23.60 | 177.41 / 177.72 | 176.80 / 175.10 |

Both benchmarks time staging through fence completion after warmup. Pipeline times are medians of seven 64 MiB runs. Throughput counts payload once in decimal GB/s. Latency is the median of 51 isolated submit-and-wait samples. Each mode checks its copy count and final bytes.

CPU timings reflect host memory and cache behavior. **PCIe H2D results were unavailable on this machine.** NVCC 12.8 compiled the CUDA targets and `cuobjdump` reported zero local and stack bytes for the verification kernel. The runtime `cudaFuncGetAttributes` check, GPU parity and graph replay require a GPU. Run `./build-rel/bench_cuda` on the target system for uncoalesced, coalesced and graph H2D results.
