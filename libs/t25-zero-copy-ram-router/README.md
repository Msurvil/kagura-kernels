# t25-zero-copy-ram-router

`t25-zero-copy-ram-router` is a standalone C++20 header-only MoE expert
router. It owns or borrows two aligned arenas, one for DMA-pinned Tier-1
slots and one for pageable Tier-2.5 slots. A successful `lookup` returns an
`ExpertLease` whose `data` field points directly at the resident slot.

`PinnedPool` and `RamPool` provide optional pool-owned arenas. They can also
wrap caller-provided storage. The Router constructor that accepts these pool
objects borrows their storage, so the pools must remain alive for the Router's
lifetime.

The lookup and release paths use an atomic reader-count/writer-bit state and
an atomic occupancy bitset. Eviction acquires the writer bit only when the
reader count is zero, clears the expert descriptor, and advances a generation
epoch. No promotion, demotion, lookup, or eviction copies slot bytes. The
explicit `load` API copies once while initially populating a slot. `install`
publishes caller-prepared slot contents with zero copies.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
./build/bench_t25_router
```

The library is MIT licensed and has no third-party dependencies. Include
`t25/zero_copy_ram_router.hpp` and link with C++20 and the platform threading
library when needed.
