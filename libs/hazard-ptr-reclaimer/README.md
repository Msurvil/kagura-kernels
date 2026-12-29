# hazard-ptr-reclaimer

Header-only C++20 hazard pointers (HP), epoch-based reclamation (EBR) and an
atomic cell for immutable snapshots. MIT licensed, standard library only.
Include `include/` or use `add_subdirectory` and link `hpr::reclaimer`.
The target must have lock-free pointer, boolean and 64-bit atomics.

## Swap a routing table

```cpp
#include <hazard_ptr_reclaimer/read_mostly_cell.hpp>
#include <array>
#include <memory>

using Table = std::array<unsigned, 2>;
using Domain = hpr::HazardDomain;  // Or hpr::EpochDomain
Domain domain(2);
hpr::ReadMostlyCell<Table, Domain> routes(domain, std::make_unique<Table>(Table{80, 20}));

unsigned first_weight(Domain::Thread& reader) {
    auto view = routes.read(reader);
    return (*view)[0];
}

bool update(Domain::Thread& writer, std::unique_ptr<Table>& next) {
    return routes.try_store(writer, next);
}
```

Each worker calls `auto thread = domain.register_thread();` once and passes
that registration by reference. See [routes.cpp](examples/routes.cpp) for a
reader holding the original table across a writer's exchange.

- Choose 1–64 slots at construction (default 64). Exhaustion throws
  `std::length_error`. Each registration is thread-confined and supports one
  live guard or view. Use another slot for nested reads. Keep references to
  the snapshot inside the view's lifetime.
- Reads after registration are wait-free at the algorithm level. They perform
  a fixed number of atomic operations with no allocation, locks or retries.
  A successful `try_store` consumes a non-null replacement and publishes it
  with one atomic exchange. Concurrent writers may replace each other's work.
- Retire storage is preallocated per slot. HP has 128 entries, EBR has three
  bags of 128. A stalled reader can delay reclamation. If a scan cannot make
  room, `try_store` returns false and leaves both snapshots in place. Retry
  later or coalesce updates. A successful write can run destructors inline.
  Keep destruction nonthrowing, nonblocking and independent of the registration.
- Stop workers and release registrations before destroying cells and then the
  domain. The cell deletes its current snapshot. `domain.reclaim_all()` drains
  retired objects and returns false if any slot is registered. Exclude new
  registrations during shutdown. The domain destructor also drains the lists.

## Reclamation rules

For raw `std::atomic<T*>` sources, construct `hpr::HazardGuard guard(thread);`
or `hpr::EpochGuard guard(thread);` and dereference only the result of
`guard.protect(source)` while protected. Use the same domain throughout.
Unlink with `exchange(..., std::memory_order_acq_rel)` or stronger, then pass
the old pointer to `thread.try_retire(old)`. On false, retain the pointer and
retry retirement. Never republish, delete or retire an accepted pointer again.
Objects must support scalar `delete`.

**HP.** The guard publishes a candidate and reloads the source until it
matches. Reprotecting replaces the previous hazard. The cell avoids that retry
loop by announcing entry before loading and then publishing the exact pointer.
A scan seeing an entry marker defers the batch. Otherwise, it deletes only
entries absent from the hazard slots.

**EBR.** A reader publishes its epoch before loading the pointer. A writer
tags the removed object after unlink. The monotonic counter can advance only
when every pin is current or inactive. A reader of the removed object therefore
blocks the second advance past its retirement epoch. Two advances make the bag
safe to drain. The counter saturates before wraparound.

`thread.scan()` checks the calling slot's list against all reader slots.
It runs automatically every 64 retirements and on capacity pressure.
Survivors stay with the slot across registrations until a later scan or shutdown.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. For multi-config MSVC builds add
`--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DHPR_WARNINGS_AS_ERRORS=ON
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_reclaimer

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++-18 -DHPR_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

All six tests passed on Linux x86-64 with GCC 13.3 Release and Clang 18.1
ASan/UBSan with leak detection. Tests check exact destruction before and after
guard release, slot reuse, bounded retirement and zero live objects at shutdown.
For each domain, four readers verify every snapshot's checksum while two
writers perform 200,000 swaps each. A separate test makes 200,000 raw pointer
exchanges per domain.

## Measured reader performance

GCC 13.3, `-O3`, Linux x86-64, four available CPUs. Median of five warmed
read-only trials with one million total operations per trial. Each operation
protects, reads one 64-bit value and releases protection. Throughput is aggregate
across four readers. Scheduling and hardware affect these results.

| Method | 1 reader, ns/op | 4 readers, M reads/s |
|---|---:|---:|
| HazardGuard | 2.58 | 863.20 |
| HP cell | 2.20 | 810.39 |
| EpochGuard | 2.58 | 827.21 |
| EBR cell | 2.51 | 602.02 |
| std::shared_mutex | 5.18 | 21.92 |
