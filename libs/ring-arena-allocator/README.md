# ring-arena-allocator

Three header-only C++20 allocators for raw bytes. MIT licensed, with no third-party dependencies. Include [ring_arena.hpp](include/ring_arena.hpp) directly, or use `add_subdirectory(ring-arena-allocator)` and link `ring_arena::ring_arena`.

```cpp
#include <ring_arena.hpp>

int main() {
    using namespace ring_arena;
    alignas(64) std::byte memory[4096];
    FrameArena frame(memory, sizeof memory);
    {
        ScopedMark mark(frame);
        if (!frame.allocate(128, 64)) return 1;
    } // rewinds to the mark

    RingScratch ring(8192);
    auto chunk = ring.acquire(512, 32);
    if (!chunk) return 1;
    chunk.data()[0] = std::byte{42};
    if (!ring.release(chunk)) return 1;

    SlabPool pool(128, 64, 32, true); // bytes per block, count, alignment, redzones
    auto h = pool.allocate();
    auto* p = pool.get(h);
    if (!p) return 1;
    p[0] = std::byte{42};
    if (!pool.deallocate(h) || !pool.verify_integrity()) return 1;
}
```

## Lifetime and failure rules

- **FrameArena** and **RingScratch** take a byte capacity for owned, 4096-byte-aligned storage, or a writable `(void*, size)` span that must outlive the allocator. Alignment padding accounts for the actual base address.
- **FrameArena** bumps forward. Destroy marks in reverse order. `reset()` invalidates all outstanding marks and allocations. Rewind and reset preserve the peak.
- **RingScratch** returns contiguous buffers. Release in FIFO order. Foreign, stale, duplicate and out-of-order releases return `false`. A request can fail if the free bytes are split across the end. The skipped tail becomes available once the last pre-wrap buffer is released.
- **SlabPool** owns its storage. An intrusive free list supports O(1) allocation and arbitrary-order release. `get(h)` checks pool, index and 64-bit generation, returning `nullptr` for stale handles. Invalid frees return `false`. Ring tickets and slab generations stop before rollover.
- **Redzones** default to off. Set `RING_ARENA_DEFAULT_REDZONES=1` consistently across translation units or pass the fourth pool argument. Guarded pools check 16 bytes on each side before allocating or freeing a slot. Corruption fails that operation without changing the pool. `verify_integrity()` scans every slot and the free list in O(n).

Requests require a positive size and power-of-two alignment from 1 to 4096 bytes (default `alignof(std::max_align_t)`). Invalid requests, overflow and exhaustion return a null pointer or empty handle. Failed construction leaves zero capacity. A handle's boolean conversion reports initial allocation success. Discard handles and pointers after release.

All hot paths use preallocated memory and make no OS calls. Synchronize shared use externally and destroy any objects you construct before reclaiming storage.

Each allocator reports `capacity_bytes()`, `used_bytes()`, `remaining_bytes()` and lifetime `peak_bytes()`. Frame and ring usage includes reserved padding and pending wrap gaps. Slab usage counts payload bytes only.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j2
ctest --test-dir build-release -C Release -j2 --output-on-failure
./build-release/bench_arena

# GCC or Clang, separate ASan + UBSan build
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DRING_ARENA_SANITIZERS=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

With a Visual Studio generator, run `build-release\Release\bench_arena.exe`. The tests include 50,000 deterministic randomized operations per allocator.

## Benchmark

Linux x86-64, GCC 13.3, `-O3 -DNDEBUG`. Median ns/op over seven timed samples after warm-up. Each batch allocates 32 blocks, writes one byte per block and releases in allocation order or resets the frame once. Timings include reclamation and exclude allocator construction. Slab guards were disabled. Cache behavior and system heap reclamation can cause large differences between sizes.

| Bytes | FrameArena | RingScratch | SlabPool | malloc/free |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.92 | 4.23 | 8.83 | 10.13 |
| 128 | 0.92 | 4.23 | 8.80 | 19.62 |
| 256 | 0.92 | 4.23 | 8.83 | 20.22 |
| 512 | 0.92 | 4.23 | 8.88 | 19.82 |
| 1024 | 0.92 | 4.24 | 8.83 | 26.65 |
| 2048 | 2.64 | 4.08 | 8.19 | 27.28 |
| 4096 | 6.14 | 3.74 | 7.61 | 25.83 |
| 8192 | 6.15 | 3.72 | 7.62 | 316.89 |
| 16384 | 6.39 | 4.36 | 7.65 | 19.79 |
| 32768 | 6.56 | 4.42 | 7.63 | 1673.02 |
| 65536 | 6.62 | 4.38 | 7.62 | 18.29 |
