# kv-block-compactor

A deterministic C++20 planner for paged KV caches. It uses only the standard
library and leaves physical storage and synchronization to the engine.
[MIT licensed](LICENSE).

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release --output-on-failure -j2
./build/kv_compactor_sim
./build/bench_kv_compactor

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKVBC_SANITIZERS=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san --output-on-failure -j2
```

Use GCC, Clang or MSVC with C++20 support. Visual Studio places Release
executables in `build/Release`. The combined sanitizer option needs GCC or
Clang. For library-only builds set `BUILD_TESTING` and `KVBC_BENCHMARK` to
`OFF` and link the `kv_block_compactor` target.

## Planning

```cpp
#include <kv_block_compactor/compactor.hpp>

kvbc::Pool pool{std::vector<kvbc::BlockFlags>(8), {{7, 2}, {7, 5}}};
auto stats = kvbc::analyze(pool);                 // refcounts[7] == 2
auto plan = kvbc::plan_compaction(pool, 3, 1);   // two steps, one copy each
// 7 -> 0 updates both prefixes. 5 -> 1 leaves {{0, 2}, {0, 1}}.
```

- `analyze` derives refcounts from all logical mappings. Free spans use
  `{begin, length}`. Fragmentation is 1 − largest span / total free, or zero
  for a full pool. The optional high watermark is the **last allocated index**.
  Reclaimable tail blocks are the free suffix available for immediate release.
- `plan_compaction(pool, target, budget)` clears **[target, N)** by filling the
  lowest holes from the highest sources. Every distinct live tail block must
  move and moves once. Shared aliases travel together.
- `plan_remap(pool, moves, budget)` takes simultaneous `Relocation{src, dst}`
  pairs. Omitted live pages stay put. Each free-ended path drains backwards.
  A closed cycle needs one extra transfer to save its first payload before
  overwriting it. Thus the minimum is **moved pages + nontrivial cycles**.
  Both planners take linear time and space in blocks, mappings and sequences.
- Pinned and immutable slots stay reserved even with no references.
  `plan_write(pool, seq, logical_idx)` detaches just the writer from a shared
  or immutable page before mutation. A private mutable page needs no copy.
  Pins forbid detachment.
- Malformed inputs, collisions and zero budgets throw `std::invalid_argument`.
  Infeasible watermarks and unavailable CoW storage throw `std::runtime_error`.
  Planning leaves the input unchanged.

## Running a plan

Execute each step in order with readers excluded. Complete each `Copy` before
reusing its source. Apply `UpdateMapping` to `sequences[seq][logical_idx]`.
Publish the whole step before resuming readers. Reserve the plan's slots and
keep its mappings stable between steps. The default budget is unlimited.

A cycle uses one scratch slot, preferably a hole left after draining paths.
`plan.scratch == N` requires one external block. A `SwapViaScratch` costs
three transfers (a → scratch, b → a, scratch → b). A cycle larger than the
budget uses individual copies and temporarily maps the least-shared pivot to
scratch. This slot must remain addressable between steps, even at budget one.
No transfer destroys the last unread copy. Recovery from an interrupted step
requires engine-side progress tracking and synchronization.

## Measured results

Linux, GCC 13.3, Release `-O3`. The seeded simulator verified 20,000 states
in **0.22 s** with 265,613 transfers and 23,245 cycles. It checks live payloads
after every transfer, every logical page byte-for-byte at each step boundary,
and the copy bound by independently merging connected components. All 10 CTest
cases also passed under Clang 18 ASan + UBSan with leak detection.

The benchmark times planning alone over 101 samples after 8 warmups. Groups
of eight sequences share eight prefix blocks. Tail targets equal the live
block count. All 16 cases met the copy lower bound. Selected results follow.

| Plan | Blocks | Sequences | Occupancy | Median µs | p95 µs | Copies / minimum |
|---|---:|---:|---:|---:|---:|---:|
| Tail | 4,096 | 32 | 30% | 14.69 | 14.86 | 864 / 864 |
| Tail | 8,192 | 64 | 60% | 40.36 | 47.62 | 1,968 / 1,968 |
| Tail | 16,384 | 128 | 90% | 95.27 | 103.79 | 1,488 / 1,488 |
| Tail | 32,768 | 256 | 60% | 245.62 | 260.11 | 7,831 / 7,831 |
| Tail | 32,768 | 256 | 90% | 212.45 | 226.44 | 2,936 / 2,936 |
| One cycle | 32,768 | 256 | 90% | 970.28 | 992.41 | 29,492 / 29,492 |
