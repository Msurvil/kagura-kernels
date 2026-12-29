# ddr5-hugepage-2m-expert-slab

A C++20 fixed-capacity pool for equal-sized expert buffers. One OS mapping holds the slots and an indexed free list. Construction prefaults the mapping. Allocation and return use a mutex and O(1) list operations with no heap allocation or mapping growth. MIT licensed, with only the standard library and native OS APIs.

## Use

Add this directory with CMake `add_subdirectory` and link `ddr5::expert_slab`.

```cpp
#include <ddr5/expert_slab.hpp>

int main() {
    constexpr std::size_t MiB = 1024 * 1024;
    ddr5::slab_options options{
        .slot_bytes = 2 * MiB,
        .slot_count = 16,
        .byte_ceiling = 34 * MiB,
        .prefault_threads = 4
    };
    ddr5::expert_slab pool(options);
    void* slot = pool.try_allocate();
    if (!slot) return 1;
    // Use up to pool.slot_bytes() bytes. Destroy any objects before return.
    return pool.deallocate(slot) ? 0 : 1;
}
```

- Exhaustion returns `nullptr`. Returns of null, foreign, interior or already-free pointers fail without changing the list. A stale pointer cannot be distinguished from a new allocation at the same address. Discard pointers after return. Reused bytes are not cleared.
- The pool owns its mapping even when slots are checked out. Finish all access before destruction. `owns()` checks slot boundaries and `in_use()` reports the current count.
- The first-touch workers write each native page before construction returns. Zero selects hardware concurrency, limited by mapping size. At most 64 threads participate, including the caller. The OS schedules them.

## Ceiling and page selection

`plan_slab(options)` checks the layout without allocating the slab. Alignment defaults to 64 and must be a power of two from `alignof(std::size_t)` through the native page size. The minimum mapping is

```text
stride  = round_up(slot_bytes, alignment)
minimum = round_up(slot_count * (stride + sizeof(size_t)), native_page_size)
```

The hard per-pool ceiling covers this mapping, including all metadata and padding. The pool object and temporary thread resources are separate. Invalid geometry throws `std::invalid_argument`. Overflow or insufficient budget throws `std::length_error` before mapping. OS mapping failure throws `std::system_error`. Construction failures release acquired storage.

The default `prefer_huge` requests explicit 2 MiB pages only when rounding fits the ceiling. A tight budget preserves the requested slot count and skips unaffordable padding. Native pages are typically 4 KiB.

- Linux tries `MAP_HUGETLB` with the 2 MiB size selector, then anonymous memory with `MADV_HUGEPAGE` when large enough. A successful hint allows mixed backing. `base_only` skips explicit pages and requests `MADV_NOHUGEPAGE`.
- Windows tries `MEM_LARGE_PAGES` when the system size is 2 MiB. It can enable an assigned **Lock pages in memory** privilege on a temporary thread token. Missing privileges or unavailable large pages fall back to regular `VirtualAlloc`. `base_only` goes straight to regular pages.

Use `backend()` to inspect the allocation path and `mapped_bytes()` for the actual mapping size.

## Build and verify

Use CMake 3.20+ with GCC or Clang on Linux, or MSVC 19.44 on Windows. The commands below use the repository's build semaphore. Outside this workspace the `oss-build-slot` prefix is optional.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/slab_sweep

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDDR5_SANITIZERS=ON
oss-build-slot cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

The sanitizer configuration is for Linux. Tests include a reference free list, randomized layout checks, contention, global C++ allocation counters, and OS mapping release checks. Linux additionally checks residency with `mincore` and injects mapping and advice failures.

## 512 MiB random-slot sweep

This GCC 13.3 Release run used Linux 6.8 on a Ryzen 7 5800X under KVM with four vCPUs, 4 KiB base pages and no reserved hugetlb pages.

| Policy | Backend | Mapped MiB | Huge MiB | Median ns/load | Min ns/load |
|---|---|---:|---:|---:|---:|
| `base_only` | Base pages | 513 | 0 | 35.86 | 31.06 |
| `prefer_huge` | THP hint | 514 | 402 | 21.19 | 18.81 |

Each run follows the same shuffled cycle through 131,072 slots of 4 KiB, using one varying cache-line offset per slot. After three warm-up sweeps, each of nine samples times four sweeps. The next address depends on the preceding load. This measures TLB-sensitive latency including cache and memory effects. Setup and teardown are outside the timer.

The 512 MiB payload excludes the 1 MiB free list and any page padding. Linux huge MiB is a post-sweep `/proc/self/smaps` snapshot for anonymous memory. Ambiguous counts appear as `unknown`. Explicit mappings report their full size. Huge-page coverage and latency vary with memory pressure and host scheduling.
