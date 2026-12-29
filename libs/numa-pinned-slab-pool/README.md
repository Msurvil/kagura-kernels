# numa-pinned-slab-pool

Thread-safe C++20 slab pool with no third-party dependencies. Linux uses
`posix_memalign` and `mlock`. Windows uses `VirtualAlloc` and `VirtualLock`.
Page locking keeps memory resident. The OS chooses NUMA placement.

## Use

Link the CMake target `numa::slab_pool`. Both per-pool budgets are mandatory.

```cpp
#include <numa/slab_pool.hpp>

int main() {
    constexpr std::size_t MiB = 1024 * 1024;
    numa::PinnedSlabPool pool(64 * MiB, 8 * MiB, 65536); // total, pinned, alignment
    auto slab = pool.acquire_slab(90000, true);           // 128 KiB, try to lock
    if (!slab) return 1;
    slab.data()[0] = std::byte{42};  // Safe even if slab.is_pinned() is false
    pool.release_slab(slab);         // Also automatic on destruction or reset()
    pool.trim_unused();
    return pool.stats().active_slabs == 0 ? 0 : 1;
}
```

- Alignment can be 4 KiB (default), 64 KiB or 2 MiB. Other values throw
  `std::invalid_argument`. Requests round up to power-of-two classes from
  64 KiB through 16 MiB. `size()` reports capacity. Contents are uninitialized.
- Zero, oversize, over-budget and failed allocations return an empty handle.
  `true` requests a lock. A pin budget or OS refusal returns usable unlocked
  memory and increments `pin_fallbacks` once. The default `false` returns unlocked memory.
- Move-only handles may outlive the pool. Cache hits and returns use O(1)
  free lists. Idle slabs retain their locks and count toward both limits.
  A miss can evict idle slabs to fit the total budget. `trim_unused()` frees
  all idle slabs and returns the capacity released to the allocator.
- `stats()` takes one synchronized snapshot. Active capacity is `allocated_bytes`
  minus `cached_bytes`. `pinned_bytes` includes cached locks. `active_slabs`
  counts live handles. `peak_bytes`, `recycle_hits` and `pin_fallbacks` survive trimming.
- `max_total_bytes` covers rounded slab capacity. Allow extra room for allocator
  overhead, metadata and virtual address reservations. `max_pinned_bytes` caps
  locked capacity. `numa::available_ram_bytes()` reads Linux `MemAvailable` or
  Windows `GlobalMemoryStatusEx` and returns `std::nullopt` on failure. Account
  for container and process limits separately when choosing budgets.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. On Windows, run the Release commands
from an MSVC developer shell with Ninja.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_slab_pool

# Linux with Clang or GCC
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSLAB_POOL_SANITIZERS=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-asan -j2 --output-on-failure
```

Linux x86-64 passed 8/8 tests in GCC 13.3 Release and Clang 18.1 ASan + UBSan,
including four threads × 50,000 operations. Release verified real lock success
and fallback with a zero `RLIMIT_MEMLOCK`. Sanitizers may intercept `mlock`.

## Benchmark

Linux x86-64, GCC 13.3 `-O3`. Median ns per acquire/release or allocation/free
pair over seven batches of 20,000 after warmup. Single thread, 4 KiB alignment,
no page locking or payload access. Direct allocation costs depend on the
system allocator. Windows uses `_aligned_malloc` and `_aligned_free`.

| Slab (KiB) | Pool hit (ns) | `aligned_alloc` + `free` (ns) |
| ---: | ---: | ---: |
| 64 | 18.5 | 33.9 |
| 128 | 18.6 | 7596.0 |
| 256 | 18.7 | 7925.0 |
| 512 | 18.6 | 7520.2 |
| 1024 | 18.7 | 9213.5 |
| 2048 | 18.8 | 9761.1 |
| 4096 | 18.8 | 9789.2 |

[MIT License](LICENSE)
