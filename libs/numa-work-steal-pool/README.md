# numa-work-steal-pool

MIT-licensed C++20 library for synchronous CPU kernel fan-out. It uses only the
standard library and OS threads. Thread affinity and NUMA placement are left to
the host application.

## Use

Add this directory with CMake's `add_subdirectory` and link
`numa::work_steal_pool`. The pool constructor takes a background worker count,
idle spin iterations and per-thread deque capacity. The caller also runs tiles
and steals work. Zero workers runs the same tree locally.

```cpp
#include <numa_work_steal_pool/work_steal_pool.hpp>
#include <functional>

double scale_and_sum(float* x, std::size_t n, numa::WorkStealPool& pool) {
    pool.parallel_for(0, n, 256, [&](std::size_t lo, std::size_t hi) {
        for (auto i = lo; i < hi; ++i) x[i] *= 2.0f;
    });
    return pool.parallel_reduce(0, n, 256, 0.0,
        [&](std::size_t i) { return static_cast<double>(x[i]); }, std::plus<>{});
}

// Construct once and reuse across kernels.
numa::WorkStealPool pool(3, 1024, 256);
```

- Ranges are half-open `std::size_t` intervals. A callback taking two indices
  receives one tile of at most `grain` elements. A unary callback runs once per
  index. Empty or reversed ranges do no work. Zero grain throws
  `std::invalid_argument`.
- Tile boundaries are fixed. Execution order varies. Reductions fold each tile
  in index order and combine adjacent tiles in a fixed binary tree, applying
  `init` once on the left. For a fixed grain and pure callbacks, scheduling and
  worker count preserve the grouping. Changing grain can change rounding.
- Workers spin for the configured number of scans, then park with C++20 atomic
  wait. Queues and threads are allocated at construction. Successful calls use
  stack frames and no scheduler heap allocations. A full queue runs the split
  inline. Keep reduction values small and callbacks safe for concurrent use.
- Nested calls reuse the executing thread's deque. One external caller owns the
  submission deque at a time. Concurrent external callers run their trees
  inline. Avoid blocking on other tiles. Calls join published tasks before
  returning or rethrowing a callback exception. Finish submissions before
  destruction, which wakes and joins the workers.

The standalone `<numa_work_steal_pool/chase_lev_deque.hpp>` provides
`numa::ChaseLevDeque<T>` for default-constructible, trivially copyable values
with lock-free atomics. It requires lock-free 64-bit indices and a positive
power-of-two capacity. One owner calls `owner_push_bottom` (false on full) and
`owner_pop_bottom` (LIFO). Thieves call `thief_steal_top` (FIFO). Pop and steal
return `std::optional<T>`. A failed steal can also mean a lost race.

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC. For multi-configuration generators
add `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_work_steal

# GCC or Clang with ASan and UBSan
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNUMA_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

## Measurements

One Linux run with four available CPUs, GCC 13.3, `-O3`, grain 1 and 1,024
spin iterations. Counts include the caller. Timings depend on system load.

Four-thread `parallel_for` latency in microseconds, including join, for one
increment per tile on separate cache lines (100 warmups, 2,000 samples).

| Tiles | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| Median | 0.72 | 0.95 | 1.34 | 1.76 | 2.52 |
| p95 | 1.00 | 1.30 | 1.64 | 2.11 | 2.91 |

Imbalanced kernel with 256 tiles. The first 32 perform 64 times as many
multiply-adds as the rest. Both teams reuse threads and check the results.
Times are medians in microseconds over 51 samples after five warmups.

| Threads | Contiguous static split | Work stealing | Speedup |
|---:|---:|---:|---:|
| 2 | 359.20 | 206.52 | 1.74× |
| 3 | 363.46 | 144.90 | 2.51× |
| 4 | 357.34 | 167.97 | 2.13× |
