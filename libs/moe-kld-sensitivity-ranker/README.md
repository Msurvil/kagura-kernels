# moe-kld-sensitivity-ranker

A standalone MIT-licensed C++20 library for allocating high-precision and dynamic
low-precision MoE expert slots under one VRAM budget. It uses only the standard library.

## Build and run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_kld_ranker
./build-release/sweep_kld_ranker
./build-release/sweep_kld_ranker 0 > slots.csv
```

With a Visual Studio generator, use `--config Release` for the build, `-C Release`
for CTest and run the executables in `build-release/Release`. To embed the library,
use `add_subdirectory(moe-kld-sensitivity-ranker)` and link `moe_kld::ranker`.

```cpp
#include <moe_kld/ranker.hpp>
#include <iostream>

int main() {
    constexpr std::uint64_t MiB = 1ULL << 20;
    moe_kld::Problem p{
        .frequencies = {{8, 4, 2, 1}, {5, 5, 4, 3}},
        .delta_kld = {0.8, 0.1},
        .bytes_hi = 9 * MiB, .bytes_lo = 6 * MiB,
        .vram_budget_bytes = 42 * MiB, .min_dyn = 1
    };
    auto best = moe_kld::solve_exact_dp(p, {.w_qual = 1, .w_speed = 1});
    moe_kld::write_slot_csv(std::cout, p, best);
}
```

## Model

Each nonempty row contains the same number `E` of nonnegative frequencies in descending
order. Counts or probabilities are normalized per layer. Let `P_l(k)` be the mass
of the first `k` ranks. For `h = k_hi` and `d = k_lo` the objective sums

```text
w_qual * delta_kld[l] * P_l(h) + w_speed * P_l(h + d)
```

The hit estimate assumes the two tiers cover disjoint top ranks. It is a proxy for
cache hits. Actual LRU performance depends on the routing sequence. Each layer
requires `d >= min_dyn` and `h + d <= E`. Total cost is at most `vram_budget_bytes`.
Inputs must be finite, with positive row totals, nonnegative sensitivities and
weights, and `bytes_hi >= bytes_lo > 0`. Invalid inputs and unaffordable floors
throw `std::invalid_argument`. Unrepresentable aggregate bounds throw `std::overflow_error`.

| Solver | Allocation rule |
| --- | --- |
| `solve_uniform` | Tries every common high count with the largest feasible common low count. Coverage is monotone, so this maximizes uniform utility. |
| `solve_greedy_marginal` | Starts at the floor. A priority queue ranks single high or low additions by utility gain per byte, breaking ties by layer then low tier. Keeps uniform if it scores higher. |
| `solve_exact_dp` | Multiple-choice knapsack over exact GCD-reduced byte costs, with per-layer backtracking. |

The greedy guard matters because an indivisible purchase can strand budget. It
ensures `DP >= greedy >= uniform` in utility. Greedy and DP avoid high slots on
zero-sensitivity layers. Uniform must use the same pair everywhere, so only an
entirely insensitive model guarantees zero high slots for that baseline.

### Why the DP is exact

Reserve the floor, divide both costs by their GCD, and floor the remaining budget
to `B` units. Every purchase is a multiple of that GCD. For each layer and exact
cost `c`, the recurrence maximizes `dp[l-1][c-cost(pair)] + utility(pair)` over
feasible pairs. A cheaper prefix with at least the same score dominates a costlier
one. Flat routing lets the DP group states by total high count and assign those
slots in descending sensitivity order.

For any price `t >= 0`, let `M_l = max_pair(utility - t * cost)`. The bound
`t * B + sum(M_l)` exceeds a feasible score by the sum of per-layer losses
`M_l - (utility - t * cost)` plus `t` times unused units. All terms are nonnegative.
The solver prunes prefixes above a loss limit and accepts a result only if it
closes the bound to that limit. Otherwise it widens the search up to full DP.
Costs use integer arithmetic and utilities use `long double` internally.
Worst-case time is pseudo-polynomial in the reduced budget.

## Tradeoffs and verification

`sweep_pareto_frontier(p, weights)` returns distinct nondominated exact solutions
for the supplied weight pairs. At either single-objective endpoint, DP maximizes
the other metric on ties. Weighted sweeps can miss unsupported discrete Pareto
points. The [example](examples/sweep.cpp) prints a frontier or a selected slot
table. CSV columns ending in `_mb` use MiB. The benchmark reports saved KLD as
a percentage of total sensitivity, mean layer hit percentage, and median solve
time over five runs after warm-up on synthetic power-law profiles.

CTest includes 500 seeded comparisons, exhaustive four-layer, twelve-expert
checks, tie cases, and byte-boundary tests. For ASan and UBSan on Linux, run

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```
