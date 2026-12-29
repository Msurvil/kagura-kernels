# model-memory-plan-solver

A standalone MIT C++20 library for jointly sizing weights, KV pages, expert caches and transfer buffers. It returns the minimum modeled cost under byte-exact VRAM, RAM, pinning and NVMe ceilings, or the simultaneous shortfalls. It needs only the C++ standard library.

## Use

Link the CMake target `mem_plan::mem_plan`. Capacities are bytes, bandwidths are GiB/s and times are microseconds.

```cpp
#include <mem_plan/report.hpp>
#include <iostream>

int main() {
    using namespace mem_plan;
    Problem p;
    // VRAM, RAM, NVMe, WDDM headroom, OS reserve, pin limit
    p.hardware = {24 * GiB, 64 * GiB, 256 * GiB, GiB, 6 * GiB, 12 * GiB};
    // Weight parameters, KV bytes per token, experts, parameters per expert, top-k
    p.model.layers.assign(40, {128 * MiB, 2048, 64, 20 * MiB, 2});
    p.model.layers[7].sensitivity = {1.4, 2.0, 0.4};
    p.request.context_tokens = 8192;
    p.request.min_dyn_slots = 2;
    p.request.kl_penalty_us = 18000;
    Solver solver;
    const Plan& plan = solver.solve(p);
    std::cout << to_json(plan) << '\n';
    return plan.feasible() ? 0 : 1;
}
```

Use a different `Layer` per block for heterogeneous models. Zero experts denotes a dense block. Include constant allocations such as embeddings, workspaces and other files in the model's four `fixed_*` fields. Structural errors throw `std::invalid_argument`. This includes requesting more LRU slots than experts in an expert layer. Sizes, including the full FP8 image and aggregate parameter counts, must fit in 64 bits. Arithmetic overflow throws `std::overflow_error`.

`Solver::solve` reuses its output and scratch space. A repeated solve of the same input after warm-up performs zero heap allocations. A larger search can grow these buffers. The next solve overwrites the reference. Use one solver per thread or the owning `mem_plan::solve(p)` shortcut.

## Optimization model

- Each layer chooses its non-expert precision, FP8 static prefix, compressed tail precision and number of dynamic LRU slots. FP8, MXFP4, 2-bit and 1.5-bit use 8, 4, 2 and 1.5 bits per parameter, rounded up to a byte per tensor. NVMe holds the entire expert image including the prefix. VRAM holds all non-expert weights, the prefix and the chosen tail slots.
- KV pages equal the larger of `min_ctx_pages` and `concurrency * ceil(context_tokens / page_tokens)`. A page covers all layers. Extra unused pages give no speed benefit. Decode reads one sequence's requested KV context per token.
- The inclusive host cache has uniform slots sized for the largest selected expert. After fixed allocations, reserves and staging, it fills tier 1 up to the pin limit and tier 2.5 with the remaining RAM, capped at the total expert count. This minimizes miss cost for ordered bandwidths. Each staging option specifies matched device and pinned buffers in slot units and the fraction of transfer latency exposed after overlap.
- The rank model approximates cumulative hit probability by `H(r) = (r / expert_count)^rank_exponent`. For core size `c` and LRU count `d`, VRAM hits have probability `H(c+d)`. Conditional on a miss, the host uses its own rank curve over all expert IDs. Tier 1 covers the first pinned ranks, tier 2.5 the next pageable ranks, and NVMe the remainder.
- Latency sums base time, KV reads, dense reads and top-k expert reads at VRAM bandwidth. Expert read size averages FP8 and tail bytes with probabilities `H(c)` and `1-H(c)`. Misses add the exposed expected tail transfer time, including NVMe read setup. Predicted decode throughput is `1e6 / latency_us`. Calibrate the bandwidths, rank exponents, overlap and KL coefficients to the workload.
- The objective minimizes `latency_us + kl_penalty_us * weighted_kl`. Layer sensitivity weights multiply dense KL and the popularity-weighted FP8/tail KL. A zero penalty optimizes throughput. Higher penalties can select slower, more accurate plans.

The solver enumerates possible slot widths and staging options. Each layout uses an exact multiple-choice knapsack DP over byte counts. Lagrangian prices give lower bounds for pruning against feasible solutions. The DP removes dominated states and retains backpointers, dropping the disk dimension when the FP8 image fits. There is no capacity binning or card-specific cap. Optimality applies to this discrete model with floating-point scores. Time and space can grow exponentially with the number of nondominated states.

Feasibility uses the joint minimum of packed weights, expert image, required LRU slots, KV pages and staging. The same minimum satisfies all budgets if it fits. On failure, `plan.shortfall` gives the extra bytes required per limit. The pin shortfall overlaps total RAM. `to_json` uses fixed field order, locale-independent numbers and byte counts. `to_markdown` includes a VRAM bar and per-layer tables. Both report exact shortfalls in MiB.

## What-if sweeps

```cpp
constexpr std::array tokens{4096u, 8192u, 16384u, 32768u, 65536u, 131072u};
constexpr std::array concurrency{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
constexpr std::array cards{16 * GiB, 24 * GiB, 32 * GiB, 48 * GiB, 80 * GiB, 96 * GiB};
for (const auto& result : sweep(p, tokens, concurrency, cards))
    std::cout << to_markdown(result);
```

Results follow the Cartesian product in argument order, with VRAM changing fastest. Each scenario uses its own ceilings and preserves infeasible results.

## Build and verify

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/mem_plan_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DMEM_PLAN_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

`oss-build-slot` is a local build scheduler. Omit the prefix where unavailable. Use CMake 3.20+ and a C++20 compiler. Multi-configuration generators take `--config Release` for builds and `-C Release` for tests. The sanitizer option requires GCC or Clang. Eight tests cover independent exhaustive scoring, accounting, latency, boundaries, sweeps, export determinism, 1,600 seeded randomized cases and warmed allocations.

## Benchmark

The benchmark prints complete allocation tables. Each layer has 64 experts of 20 Mi parameters, top-2 routing and 128 Mi non-expert parameters. The request uses 8,192 tokens, one sequence, two minimum LRU slots and an 18,000 us KL penalty. Hardware includes 64 GiB RAM and 256 GiB NVMe. Times are measured median solve milliseconds over five warm runs after one warm-up, excluding reporting. Decode rates are model predictions.

Measured on Linux with GCC 13.3 in Release mode.

| Layers | Card GiB | Solve ms | VRAM used MiB | Modeled tok/s | Weighted KL |
|---:|---:|---:|---:|---:|---:|
| 40 | 16 | 33.942 | 15359 | 79.670 | 0.293560 |
| 40 | 24 | 32.297 | 23549 | 137.771 | 0.267320 |
| 40 | 32 | 29.667 | 31744 | 195.314 | 0.188260 |
| 40 | 48 | 29.609 | 48124 | 177.981 | 0.105100 |
| 40 | 96 | 28.346 | 50964 | 175.763 | 0.099690 |
| 64 | 16 | 69.537 | 15359 | 33.561 | 0.523920 |
| 64 | 24 | 69.107 | 23549 | 45.353 | 0.474320 |
| 64 | 32 | 60.208 | 31744 | 64.906 | 0.461200 |
| 64 | 48 | 47.927 | 48124 | 124.222 | 0.336122 |
| 64 | 96 | 45.697 | 81684 | 109.507 | 0.162300 |

The 64-layer plan grows from 23,549 MiB at 24 GiB to 81,684 MiB at 96 GiB. The additional space lets the optimizer reduce distortion. With this penalty, the 96 GiB plan accepts some extra read time compared with the 48 GiB plan.
