# cpu-llc-scratch-arena

A standalone MIT-licensed C++20 library for per-worker scratch memory in
mixture-of-experts inference. Pool construction allocates storage up front.
Allocation, frame push/pop and round reset take constant time and use no heap
memory. Link the CMake target `llc_scratch::llc_scratch`. Only the standard
library and platform threading facilities are required.

## Worker loop

Construct one pool before starting the workers. Each worker binds its own ID
once. This example runs worker zero on the calling thread.

```cpp
#include <llc_scratch/pool.hpp>

int main() {
    using namespace llc_scratch;
    PerCoreScratchPool pool(1, 64 * 1024);
    WorkerBinding binding(pool.worker(0));
    auto& arena = *WorkerBinding::current();

    for (int round = 0; round < 100; ++round) {
        auto scores = arena.alloc<float>(8);
        if (!scores) return 1;
        for (int expert = 0; expert < 8; ++expert) {
            ScratchFrame route(arena);
            auto tmp = arena.alloc<float>(4096, 256);
            if (!tmp) return 2;
            tmp.data[0] = static_cast<float>(round + expert);
            scores.data[expert] = tmp.data[0];
        } // Each route rewinds its own scratch. Scores survive until reset.
        if (arena.reset_round() != ScratchError::none) return 3;
    }
}
```

* `alloc<T>(count, alignment)` starts an uninitialized array of trivial,
  default-constructible, unqualified elements. Write before reading. The
  address satisfies the largest of 64 bytes, `alignof(T)` and the requested
  power of two, up to 4096. Padding counts toward `used()`.
* A failed allocation returns null and a `ScratchError` in `.error`. Zero
  counts, invalid alignment, size overflow and exhaustion leave the cursor
  unchanged. On exhaustion the caller can retry with a shorter batch.
* Frames nest in stack order and unwind on exceptions. Discard all pointers
  allocated after a frame's mark when it exits. Reset invalidates the whole
  round and returns `frame_active` without rewinding if a frame is open.
* Each arena has 16-byte prefix and suffix canaries in every build. Frame exit,
  reset and `check_integrity()` check the arena boundaries. They cannot detect
  every overwrite between allocations. A damaged guard or out-of-order frame
  poisons the arena. Recreate the pool before reusing that worker.

## Placement and ownership

The pool stores one contiguous allocation with 4096-byte-aligned worker bases.
Its stride rounds the payload plus 144 bytes up to a multiple of 4096. The
prefix guard gets a dedicated 128-byte region. Each cursor also occupies its
own `alignas(128)` record so neighboring workers never write the same pair of
64-byte lines.

`PerCoreScratchPool(workers, bytes_per_worker)` cycles through detected
physical cores sorted by L3 domain and core. Linux uses the calling thread's
affinity mask and CPU topology in sysfs. Windows uses processor and cache
affinity masks. Missing topology falls back to logical CPU labels and a
shared domain. For a scheduler with known placements, pass a
`std::span<const CoreLocation>` in worker-ID order as the first argument.
Slots are grouped by `(l3, core, worker ID)` while IDs remain stable. Thread
pinning and NUMA policy belong to the caller.

Keep the pool alive until all workers finish. Bindings are thread-local and
exclusive. A second binding on the same thread or arena throws
`std::logic_error`. Direct access through `worker(id)` requires the same
single-owner discipline. Invalid IDs throw `std::out_of_range`. Empty pool
dimensions and unrepresentable sizes throw `std::invalid_argument` and
`std::length_error`, respectively.

## Build and verify

Use CMake 3.20 or newer and a C++20 compiler. The shared build host uses
`oss-build-slot` to limit build concurrency. Omit that prefix elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/llc_scratch_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DLLC_SCRATCH_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration Windows builds use `--config Release` when building
and `-C Release` when testing. The combined sanitizer option supports GCC
and Clang. Nine tests cover alignment, bounds, frame lifetimes, guard faults,
topology, concurrent isolation, bitwise two-expert parity, heap accounting and
a seeded cursor model. The heap test observed zero calls to allocating
`operator new` variants during 10,000 rounds and no outstanding pool allocations.

## Measured Release results

Linux x86-64, GCC 13.3, four visible cores in one L3 domain. Medians of seven
timed trials after warm-up, with 2,097,152 iterations per latency trial.

| Operation | Time |
| --- | ---: |
| Allocate 16 floats, including one reset per 256 allocations | 0.94 ns |
| Reset an empty arena, including guard checks | 1.28 ns |
| Allocate 16 floats and reset each time | 2.14 ns |

Eight unpinned threads each performed 500,000 relaxed atomic float additions
to separate counters. Barriers delimit the timed interval. The benchmark
rotates layout order and verifies all final sums.

| Counter stride | Elapsed | Million updates/s | Speedup over packed |
| ---: | ---: | ---: | ---: |
| 8 B | 65.56 ms | 61.01 | 1.00× |
| 64 B | 5.79 ms | 690.52 | 11.32× |
| 128 B | 6.59 ms | 607.43 | 9.96× |

All eight packed counters occupy one cache line. The 64-byte layout was
fastest on this oversubscribed host. The arena uses 128 bytes to isolate
adjacent line pairs on processors with spatial prefetching. Results depend on
scheduling and CPU.
