# ddr5-t25-zero-copy-lease-pool

A C++20 table of resident Tier-2.5 RAM expert arrays. CPU workers pin an
immutable array and compute through a `std::span<const T>` at its original
address. The pool moves ownership, copies no weights, and allocates nothing
on the read path. It requires lock-free 64-bit atomics and the C++ standard
library. [MIT license](LICENSE).

## Use

Add this directory with CMake's `add_subdirectory` and link `t25::t25`.

```cpp
#include <t25/lease_pool.hpp>
#include <t25/dot.hpp>
#include <array>
#include <memory>
#include <utility>

int main() {
    t25::lease_pool<std::int8_t> experts(32);
    auto weights = std::make_unique<std::int8_t[]>(2);
    weights[0] = 5;
    weights[1] = -3;
    const auto id = experts.publish(7, std::move(weights), 2);
    if (!id) return 1;

    {
        auto row = experts.try_acquire(id);
        if (!row) return 2;
        const std::array<std::uint8_t, 2> input{4, 2};
        if (t25::dot_u8s8(input, row.view()) != 14) return 3;
    } // Releases the reader bit.

    return experts.evict(id) ? 0 : 4;
}
```

- `publish(index, std::move(buffer), count)` installs or overwrites a slot.
  Supply a populated array of at least `count` elements. A custom
  `lease_pool<T, Deleter>` can return arrays to a slab. Its deleter must
  use `T*` and support nonthrowing default construction, move assignment
  and disposal. Never mutate published storage through an alias.
- `replace(ticket, std::move(buffer), count)` and `evict(ticket)` require
  that exact publication. A failed installation returns an empty ticket
  and leaves the supplied `buffer_type` with the caller. Null, zero-length
  and out-of-range publications fail. Generations start at one per slot
  and never wrap. A ticket identifies a publication without pinning it.
- `try_acquire(ticket)` checks the pool, slot and generation.
  `try_acquire(index)` accepts the current publication. An empty lease
  signals an invalid, stale, vacant, closing or full slot. A live lease
  is move-only. Its `stamp()` returns the ticket and `reset()` releases it.
- Keep the lease alive while using its view. Release all leases on a slot
  before calling a blocking writer on that slot from the same thread.
  The pool must outlive all calls, tickets and leases. Join workers before
  destroying it.

## Synchronization

Each slot has 63 reader bits and one closed bit in a single atomic word.
An acquire CAS reserves a free bit only while open. It can retry against
other readers, so acquisition is lock-free but has no per-thread time bound.
The reader checks the generation **after** pinning, even if the bitmap and
array address have both been reused.

Writers serialize per slot. A writer closes admission in one atomic operation
and uses C++20 atomic wait until all bits clear. The last reader signals it.
Release operations on the bitmap and the writer's acquire order reclamation
after the reads. A release store reopens the slot after installing the new
pointer, size and generation. Eviction leaves it closed.

The optional `dot_u8s8` operation accumulates into `int64_t` and rejects
mismatched or unsafe lengths. On x86, runtime CPU and OS checks select
scalar, AVX2 or AVX-VNNI code. Other architectures use the scalar path.

## Build and verify

Use CMake 3.21+ and a C++20 compiler with atomic wait support. The commands
below use the shared host's `oss-build-slot` wrapper. Omit that prefix on
machines without the wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/t25_bench --check

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DT25_SANITIZE=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

For Visual Studio 2022 (MSVC 19.44), use `--config Release` when building
and `-C Release` with CTest. The combined sanitizer option uses GCC or Clang.

The stress test checks 100,000 successful reads by eight workers on one slot
across 3,200 updates. Retries are counted separately. The allocation audit
intercepts ordinary and aligned global C++ allocation during 100,000 iterations.

## Measured lease cost

Linux x86-64, virtualized AMD Ryzen 7 5800X, Release. Each pair includes a
successful acquire, one resident 32-bit load and RAII release on a single
uncontended, warm slot. The benchmark checks the sum, warms up for 50,000
pairs and reports 11 batches of 1,000,000 pairs. `--check` requires both
medians below 25 ns. Contention and cold memory can increase latency.

| Compiler | Ticket median (ns/pair) | Index median (ns/pair) |
| --- | ---: | ---: |
| GCC 13.3 | 4.17 | 4.16 |
| Clang 18.1 | 4.50 | 4.13 |
