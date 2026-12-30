# graph-loop-tiling-planner

Plan nested L1, L2 and L3 tiles for matrix multiplication and direct 2D convolution.
The C++20 library uses integer arithmetic, fixed storage and no external dependencies.
It produces a schedule that a graph compiler or CPU kernel can traverse. [MIT license](LICENSE).

## Use

Add this directory with `add_subdirectory` and link `graph_tiling::planner`.

```cpp
#include <graph_tiling/traversal.hpp>
#include <cstdio>

int main() {
    namespace gt = graph_tiling;
    const auto plan = gt::solve(gt::Matmul{162, 302, 392});
    if (!plan) return 1;
    gt::for_each_tile(plan, [](gt::Block block) {
        const auto [a, b] = block;
        std::printf("M [%u,%u) N [%u,%u) K [%u,%u)\n",
                    a.w, b.w, a.n, b.n, a.k, b.k);
    });
    return 0;
}
```

| Operation | Tile axes `h,w,n,k` | Assumed storage |
| --- | --- | --- |
| `Matmul{M,N,K}` | 1, M, N, K | A[M,K], transposed B[N,K], C[M,N] |
| `Conv2D{OH,OW,IC,OC,R,S,sy,sx}` | OH, OW, OC, IC | X[IH,IW,IC], weights[OC,R,S,IC], Y[OH,OW,OC] |

Convolution covers one image with valid windows and strides defaulting to one.
Input height is `(OH-1)*sy+R` and width is `(OW-1)*sx+S`. Each last-axis
vector starts on its own cache line. Both operators accept a final `element_bytes`
argument, defaulting to four.

`plan.levels[0..2]` give L1 through L3 budgets, peak tile footprints and
whole-nest line fills. Traversal descends from L3, clipping every half-open block.
Pass a third argument of 0 (default), 1 or 2 to visit blocks at that level.
Accumulate across increasing K ranges for each output. Invalid plans yield no callbacks.

## Model and limits

The optional second argument to `solve` is a `CacheHierarchy`. Defaults are
32 KiB, 256 KiB and 8 MiB, with 64-byte lines and 80% usable capacity.
Capacities must be positive and nondecreasing, utilization 1–100%, and line
and element sizes powers of two with at least one element per line.
Check `plan.status` for invalid shapes, cache or element sizes, insufficient
capacity, or overflow of padded operand sizes or worst-case line counts.

For a tile, let `P` be the number of distinct input positions. Its height
contributes `R+(h-1)*min(sy,R)` positions and its width contributes the
analogous factor. With `E` elements per line, the resident line count is

```
(P + n*R*S) * ceil(k/E) + h*w * ceil(n/E)
```

The solver samples spatial and channel sizes, solves for the largest fitting K,
and minimizes total cold fills, breaking ties by block count. It starts at L1.
Each parent axis is a multiple of its child or spans the full extent. Sampling
becomes geometric beyond 16 multiples, so global optimality is not guaranteed.
The sequential estimate partitions the original loop order into fitting runs.
Both estimates count distinct lines once per block, including tails and repeated
halos. Reuse between blocks can reduce actual fills.

## Build and verify

The commands use the workspace's optional `oss-build-slot` launcher. Omit that
prefix elsewhere. The combined sanitizer option requires GCC or Clang.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/tiling_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGRAPH_TILING_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

## Benchmark

Seed 335597 generates 64 shapes per operator. Timings cover 32 passes through
each corpus, excluding trace replay. One Linux GCC 13 Release run measured
**4.87 µs/plan (205,379 plans/s)** for matmul and **20.70 µs/plan (48,308 plans/s)**
for convolution. Timing varies by host.

The benchmark replays the first shape of each corpus in independent fully
associative LRU caches at full capacity. It checks the cold-fill bounds and the
direction of the predicted reductions. These counts describe simulated misses.
Hardware prefetch, set conflicts and writebacks are outside the model.

| Shape | Level | Model reduction | LRU misses, sequential → tiled | LRU reduction |
| --- | --- | ---: | ---: | ---: |
| Matmul 162×302×392 | L1 | 92.68% | 1,230,228 → 95,040 | 92.27% |
| | L2 | 97.49% | 1,230,228 → 23,128 | 98.12% |
| | L3 | 0% | 14,678 → 14,678 | 0% |
| Conv 24×31 output, 113 in, 134 out, 3×3 | L1 | 97.68% | 7,203,816 → 204,992 | 97.15% |
| | L2 | 99.09% | 7,203,816 → 48,984 | 99.32% |
| | L3 | 0% | 23,208 → 23,208 | 0% |
