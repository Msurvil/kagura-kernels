# engram-hash-prefetch-ring

A zero-dependency C++20 library for looking up fixed-width rows in external N-gram
tables. Hashing, cache access, planning, cancellation and ring transfers allocate
no heap memory after construction. The application supplies I/O and worker
scheduling. Licensed under [MIT](LICENSE).

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC. The ring requires lock-free 64-bit atomics.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_engram_ring

# GCC or Clang on Linux
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENGRAM_SANITIZE=ON
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j1 --output-on-failure
```

For Visual Studio, configure with `cmake -S . -B build -A x64`, add
`--config Release` to the build and `-C Release` to CTest. The executable is
`build/Release/bench_engram_ring.exe`. Only the AVX2 translation unit uses
`/arch:AVX2` or `-mavx2`. Use `-DENGRAM_ENABLE_AVX2=OFF` for a scalar-only build.

## Use

Add the project with `add_subdirectory` and link `engram::ring`. Set
`BUILD_TESTING` and `ENGRAM_BUILD_BENCHMARK` to `OFF` for a library-only build.

```cpp
#include <engram/engram.hpp>
#include <array>

int main() {
    engram::RollingHasher hasher(1'000'003, 8);  // rows, heads
    engram::HotRowCache cache(4096, 128);        // capacity, bytes per row
    engram::ReadPlanner planner(24, 128, 1024, 65536);
    std::array<std::uint64_t, 24> misses{};

    for (auto token : {7, 11, 13, 17}) {
        const auto& frame = hasher.push(token);
        std::size_t count = 0;
        for (std::size_t n = 2; n <= frame.max_order; ++n) {
            for (std::size_t h = 0; h < hasher.heads(); ++h) {
                const auto row = frame.order(n).rows[h];
                if (cache.get(row).empty()) misses[count++] = row;
            }
        }
        if (planner.plan(std::span{misses}.first(count)) != engram::PlanStatus::ok)
            return 1;
        // Read planner.segments() and scatter the rows before the next plan.
    }
}
```

- **RollingHasher** uses independent seeded polynomial suffixes for 4 or 8 heads.
  Tokens retain their 32-bit patterns. The high half of the hash times the table
  size selects a row. Runtime CPU and OS checks select AVX2 or scalar. Forcing
  unavailable AVX2 throws. `hash_window` resets the stream and processes the last
  four tokens. Frames are borrowed until the next operation.
- **HotRowCache** probes eight open-addressed slots, then checks a preallocated
  compressed binary trie on overflow. Each trie walk tests at most 64 bits.
  Intrusive LRU updates and eviction are O(1) in capacity. Only `get` counts
  hits and misses. `put` copies one row and promotes it. Copy borrowed hits
  before replacement. Capacity is limited to 2³⁰ rows.
- **ReadPlanner** accepts the maximum batch size, row width, maximum gap, maximum
  I/O size and optional table byte offset. Call `plan(misses)`, read `segments()`,
  then use `scatter()[i]` for input position `i`. Use `unique_indices()` to
  insert each missed row once. Views expire on the next plan. The planner merges
  shared sectors and applies the gap to unpadded rows. Every read starts and ends
  on a 4096-byte boundary within the I/O size cap. A crossing row can require
  overlapping segments or return `row_too_large` if it cannot fit alone. Provide
  sector padding at EOF and any device-required buffer alignment.
- **PrefetchRing** has two slots indexed by step parity. One worker calls
  `try_prefetch(step, fill)` with a callback that writes a mutable byte span and
  returns success. Retry `busy` after the consumer releases the slot. One consumer
  calls `try_consume(step, use)` with a callback that borrows a read-only span.
  Release the slot promptly so the worker can stage two upcoming steps during
  computation. Use increasing step IDs through `PrefetchRing::max_step`.
  Consumer-side `cancel_before(k)` permanently rejects older steps. The worker
  can poll `cancelled(step)` during long reads. Keep the cache, planner and
  hasher on their owning thread.

[The benchmark](bench/bench.cpp) demonstrates the complete two-thread pipeline
with a memory-backed table and Zipf-distributed four-token phrases. Hit rate
counts individual lookups. Read amplification divides planned sector bytes by
unique missed payload bytes per batch, summed over the trace. Timings include
memory copies and exclude physical storage latency.
