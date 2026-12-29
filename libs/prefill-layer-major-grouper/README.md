# prefill-layer-major-grouper

A standalone MIT C++20 library for routing a prefill chunk through one mixture-of-experts layer. It groups token routes by expert, schedules contiguous work across workers, and moves FP32 or BF16 rows between token and expert order. All hot paths borrow caller storage and allocate no heap memory.

## Using the library

Use `add_subdirectory` and link `prefill::grouper`. This example uses an identity expert for each route.

```cpp
#include <array>
#include "prefill/planner.hpp"
#include "prefill/rows.hpp"

int main() {
    constexpr prefill::Shape shape{2, 8, 2};  // tokens, experts, top_k
    constexpr std::size_t n = shape.routes(), width = 3;
    std::array<std::uint16_t, n> ids{3, 1, 1, 6}, indices{};
    std::array<float, n> weights{0.75f, 0.25f, 0.5f, 0.5f}, gates{};
    std::array<std::uint32_t, shape.experts + 1> offsets{};
    std::array<std::uint16_t, shape.experts> active{};
    std::array<std::uint8_t, n> ranks{};
    auto [status, b] = prefill::group(shape, ids, weights,
                                      {offsets, active, indices, gates, ranks});
    if (status != prefill::Status::ok) return 1;

    std::array<float, shape.tokens * width> input{1, 2, 3, 4, 5, 6}, output{};
    std::array<float, n * width> rows{};
    if (prefill::gather(b, width, input, rows) != prefill::Status::ok) return 2;

    using Planner = prefill::LoadBalancedBucketPlanner;
    std::array<prefill::Worker, 2> team{};
    std::array<prefill::Tile, Planner::max_tiles> tiles{};
    auto [ready, plan] = Planner::plan(b, team, tiles);
    if (ready != prefill::Status::ok) return 3;
    // Worker i may now run tile.expert on rows [tile.begin, tile.end)
    // for each tile in plan.for_worker(i). Join workers before reduction.

    if (prefill::scatter_add(b, width, rows, output) != prefill::Status::ok) return 4;
    return output == input ? 0 : 5;
}
```

### Contracts

- Use `0 <= T <= 4096`, `8 <= E <= 256`, `1 <= top_k <= E`, and a positive row width. Zero tokens produce an all-zero offset directory and empty work queues.
- Supply `N = T * top_k` IDs and gates in token-major, slot-minor order. Reserve `E + 1` offsets, up to `E` active IDs, and `N` entries each for indices, gates and ranks. Use reusable buffers for large chunks. All writable ranges must be disjoint from each other and from inputs. Keep borrowed storage alive and unchanged while using a view.
- `group` counts, prefix-sums, then scatters stably in O(N + E) time using 256 stack counters. Active IDs increase. Expert `e` owns `[expert_offsets[e], expert_offsets[e+1])`. The lengths sum to N, including duplicate routes. Gate bits are copied without normalization.
- `gather` copies token rows into CSR order. `restore_slots` reverses the route permutation bit for bit, placing row `p` at `token_indices[p] * top_k + slot_ranks[p]`. This retains all expert results separately.
- `scatter_add` reduces in ascending CSR order using `fma(gate, value, accumulator)`. It **adds to existing FP32 rows**. Zero the destination for a fresh reduction. BF16 inputs widen exactly. `BFloat16::from_float` rounds to nearest even. Select `Kernel::scalar` for the reference path. Automatic dispatch checks AVX2, FMA and OS vector support on x86.
- Check the returned `Status` before using results. Rejected shapes, out-of-range IDs and short buffers leave the outputs unchanged. Pass original, unmodified bucket views to row operations and planning.

### Scheduling

The worker span sets the worker count W (1–256). `Tiling::whole_experts` uses one job per active expert. The default `Tiling::balanced` divides large buckets into nearly equal contiguous tiles of at most `ceil(N / (8 * W))` rows. Reserve `E + 8 * W` tiles or use `Planner::max_tiles`. The planner also uses about 37 KiB of stack scratch.

Both modes assign the longest remaining job to the least-loaded worker. Equal job lengths favor lower expert IDs then earlier rows. Equal loads favor lower worker IDs. Queue position gives the wave number when synchronized execution is useful. Otherwise workers can run independently. The caller supplies the executor and expert kernels.

`plan.imbalance()` is peak assigned rows divided by mean rows, defined as 1 for empty work. With splitting, the difference between the heaviest and lightest worker is bounded by one tile. This measures row counts. Actual execution times also depend on expert cost and memory locality.

## Build and verify

CMake 3.21+ and a C++20 compiler are sufficient. The commands below use the workspace build wrapper. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/grouper_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPREFILL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Use GCC or Clang on Linux for ASan and UBSan. For MSVC 19.44, use an x64 generator and add `--config Release` to the build and `-C Release` to CTest. Set `PREFILL_ENABLE_AVX2=OFF` for a scalar-only build. Tests and the benchmark default to off when included as a subdirectory.

## Release benchmark

The benchmark reuses a fixed chunk, draws six distinct experts per token from 128 with seed 2026 and uses uniform or Zipf weights (exponent 1.2) for sampling. Each measurement is the median of nine warmed batches. Grouping excludes planning and route generation. The two imbalance columns use eight logical workers. Row timings are single-threaded at width 512.

Bandwidth is logical GB/s, counting both sides of a gather and one input read plus an FP32 read and write per scatter element. Cache reuse can raise these rates above physical memory bandwidth.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release with AVX2/FMA. Whole and split show the peak-to-mean load ratio.

| Routing | T | Group µs | Whole | Split | FP32 gather | FP32 scatter | BF16 gather | BF16 scatter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 64 | 0.796 | 1.000 | 1.000 | 92.88 | 129.92 | 87.25 | 132.45 |
| Zipf | 64 | 1.325 | 1.208 | 1.000 | 90.82 | 142.11 | 86.67 | 131.80 |
| uniform | 512 | 5.426 | 1.005 | 1.005 | 66.47 | 101.77 | 65.43 | 92.85 |
| Zipf | 512 | 9.938 | 1.146 | 1.000 | 74.70 | 107.11 | 68.50 | 96.21 |
| uniform | 2048 | 34.052 | 1.001 | 1.001 | 47.92 | 74.58 | 60.86 | 103.34 |
| Zipf | 2048 | 39.913 | 1.169 | 1.005 | 52.77 | 83.73 | 62.95 | 109.79 |
| uniform | 4096 | 69.583 | 1.003 | 1.003 | 34.19 | 67.71 | 51.26 | 89.30 |
| Zipf | 4096 | 68.935 | 1.165 | 1.005 | 33.50 | 68.98 | 49.88 | 92.67 |
