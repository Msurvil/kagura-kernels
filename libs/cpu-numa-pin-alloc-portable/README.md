# cpu-numa-pin-alloc-portable

A move-only C++20 byte buffer for Linux and Windows. The library has no external
dependencies. Link the CMake target `numa_alloc` and include the public header.

```cpp
#include <numa_alloc/portable_aligned_buffer.hpp>

void prepare() {
    numa_alloc::PortableAlignedBuffer buffer(64 * 1024 * 1024, {
        .PreferLargePages = true,
        .LockInRam = true,
        .PreferredNumaNode = 0,
        .Alignment = 4096
    });
    buffer.prefault_pages();
    auto bytes = buffer.bytes(); // std::span<std::byte>
    bytes.front() = std::byte{42};

    if (numa_alloc::has_reason(buffer.fallback_reason(), numa_alloc::FallbackReason::LockFailed)) {
        // The buffer is usable, but its pages may be evicted.
    }
}
```

## Allocation behavior

The default policy requests 64-byte alignment, ordinary pages, no lock and no
node preference. Alignment must be a power of two of at least 64. Storage is
zero-initialized. `size()` excludes padding and `actual_alignment()` reports the
largest power of two dividing the returned address. Empty and moved-from buffers
have null data, zero size and alignment, and no active capabilities. Moving
transfers ownership without moving the bytes. Destruction unlocks and releases
the original allocation.

With both flags enabled, the buffer tries locked 2 MiB pages, then locked system
pages (typically 4 KiB), then keeps the aligned system pages unlocked. Each flag
also works independently. `is_locked()` records successful explicit `mlock` or
`VirtualLock`. `is_large_page()` records an explicit 2 MiB allocation through
`MAP_HUGETLB` or `MEM_LARGE_PAGES`. Linux also tries `MADV_HUGEPAGE` on ordinary
pages after a large-page fallback. The hint alone leaves `is_large_page()` false.

`numa_preference_applied()` means Linux accepted `mbind(MPOL_PREFERRED)` or
Windows accepted `VirtualAllocExNuma`. Physical placement can still vary with
memory availability. A rejected preference leaves the allocation usable.

`fallback_reason()` combines the following flags. `None` means no fallback occurred.

| Flag | Meaning |
| --- | --- |
| `LargePagesUnavailable` | The OS could not supply explicit 2 MiB pages. |
| `LargePageLockFailed` | The large mapping was released and locking retried on ordinary pages. |
| `MappingFailed` | Linux used page-aligned `aligned_alloc` after ordinary `mmap` failed. |
| `LockFailed` | The final allocation could not be locked. |
| `NumaPreferenceFailed` | The final allocation has no requested NUMA policy. |

`prefault_pages()` reads and writes back a byte per system page and touches the
last byte. Call it with exclusive access before a latency-sensitive loop.
`prefault_pages(stride)` uses a positive byte stride. Strides larger than a page
can skip pages. Prefaulting preserves data and does not prevent later eviction.
Invalid alignment or zero stride throws `std::invalid_argument`. Sizes or
alignments above `PTRDIFF_MAX` throw `std::bad_array_new_length`. Exhausting the
allocation paths throws `std::bad_alloc`.

## Build and verify

Use CMake 3.21 or newer and a C++20 compiler. The commands below use the
workspace's `oss-build-slot` wrapper. Omit that prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/numa_alloc_bench 64 7

# Linux ASan and UBSan
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNUMA_ALLOC_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

With a Visual Studio generator, run `build-rel\Release\numa_alloc_bench.exe`.
Eight tests run on both platforms. A ninth Linux test forces allocation and
locking outcomes and counts live mapping bytes independently of leak detection.

## Release measurements

Linux x86-64, GCC 13, 4 KiB system pages, 64 MiB per buffer and seven trials.
The benchmark rotates case order and reports medians. Each trial times allocation,
optional prefaulting, the first full write, four warm writes averaged per pass,
and one checksummed read. Latencies are in µs/MiB and bandwidth is decimal GB/s.

| Case | Allocate | Prefault | First write | First GB/s | Warm write GB/s | Read GB/s | First-write minor faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 0.08 | 0.00 | 518.38 | 2.02 | 25.03 | 21.28 | 16,384 |
| Prefault | 0.08 | 640.79 | 42.22 | 24.84 | 25.15 | 22.74 | 0 |
| Large requested + prefault | 0.41 | 462.47 | 42.83 | 24.49 | 24.84 | 22.09 | 0 |
| Lock requested | 314.88 | 0.00 | 42.54 | 24.65 | 25.11 | 21.75 | 0 |

Prefaulting moved the fault cost into preparation. This host had no reserved
huge pages, so all seven large-page trials used the ordinary mapping fallback
with a transparent huge-page hint. All seven lock requests succeeded. Windows
reports `-1` for the Linux minor-fault counter.

MIT licensed. See [LICENSE](LICENSE).
