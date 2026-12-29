# mixed-tier-3prec-planner

A standalone, MIT-licensed C++20 library for assigning sparse MoE experts to three precisions and two memory tiers. It uses only the standard library. Planning runs on the CPU and requires no device runtime.

## Build and test

Use CMake 3.20 or newer with GCC, Clang or MSVC 19.44. The commands below use the workspace build wrapper. Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/planner_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DMOE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration generators use `--config Release` when building and `-C Release` when testing. The combined sanitizer option requires GCC or Clang. To embed the library, use `add_subdirectory` and link `moe::planner`. Set `BUILD_TESTING` and `MOE_BENCHMARK` to `OFF` for a library-only build.

## Example

```cpp
#include <moe/io.hpp>
#include <moe/trace.hpp>
#include <iostream>

int main() {
    moe::Problem p;
    p.precisions = {{{6, 0}, {4, 0.25}, {2, 1}}}; // bytes and penalty, high to low
    p.layers = {{2, {3, 1}}, {0.5, {1, 1, 2}}};  // sensitivity and frequencies
    p.fast_budget = 18;
    p.host_budget = 10;
    p.min_dyn_slots = 1;

    auto plan = moe::solve_exact(p, 0.5, 2); // lambda, byte quantum
    auto m = moe::evaluate(p, plan);
    std::cout << moe::to_json(p, plan) << '\n' << m.objective(0.5) << '\n';
    auto observed = moe::TraceSampler(p, plan).sample(100000, 17);
    std::cout << m.fast_hit_rate << ' ' << observed.fast_hit_rate << '\n';
    constexpr std::array weights{0., 0.5, 1., 4.};
    auto points = moe::pareto_frontier(p, weights, moe::Solver::Exact, 2);
    return points.empty();
}
```

## Model and guarantees

For layer `l` and expert `e`, the activation probability is `p = f[l][e] / sum(f[l]) / layer_count`. Layers may have different expert counts. Each layer needs positive finite total frequency. Frequencies, sensitivities, penalties and λ must be finite and nonnegative. In order `P_high, P_mid, P_low`, byte sizes are positive and nonincreasing, while penalties are nondecreasing.

* The KL proxy is `D = sum(p * s[l] * d[precision])`. Latency `L` is the probability of a HostTier read, so hit rate is `1 - L`. The objective is `D + λL`. A larger λ places more value on avoiding a host read.
* Each expert has one static copy. FastTier usage includes `layer_count * min_dyn_slots * bytes_high` reserved bytes, enough for each layer's largest scratch transfers. The model credits only static hits. It does not simulate LRU reuse.
* Byte counts are unsigned 64-bit integers. `evaluate` checks plan shape, labels, reserve and both capacities. Invalid inputs raise `std::invalid_argument`, insufficient capacity raises `std::domain_error`, and an unrepresentable score raises `std::overflow_error`.

| Solver | Strategy |
| --- | --- |
| `solve_uniform` | Try each feasible common precision, fill fast slots hottest first and minimize the objective. |
| `solve_greedy` | Start at low precision. Heaps rank improvements by objective decrease per additional destination byte, with free upgrades first. Migrations release source bytes. A final swap pass favors hotter experts within each precision. |
| `solve_exact` | Multiple-choice knapsack DP considers six assignments per expert. A state records used fast and host quanta. Equal states retain the lowest cost, breaking ties by lower distortion and then fewer misses. |

After reserving scratch bytes, DP rounds each footprint up and each capacity down to the quantum. The optimum is exact on this grid, subject to floating-point scoring. A one-byte quantum (default) or any common divisor of the sizes preserves byte-level optimality. Coarser rounding may exclude feasible plans. All returned plans pass the original byte checks.

For pruning, add nonnegative fast and host prices to each choice according to its usage. The sum of per-expert minimum priced costs minus the price of both capacities is a lower bound. A plan's gap above that bound equals its summed excess over the per-expert minima plus the price of spare capacity. Both terms are nonnegative. DP can discard prefixes exceeding a trial gap, with a roundoff margin, once a completed plan fits that gap. Otherwise the search widens up to the full DP. For grid capacities F and H, a full pass takes O(NFH) time, O(FH) working states and O(NFH) backpointers in the worst case. Many tied choices can make large instances expensive.

`pareto_frontier` validates each solution and removes duplicates and dominated samples. Exact solves give supported Pareto optima on the grid. A finite λ sweep can miss points, including nonsupported optima. Heuristic results are filtered only against the sampled candidates.

## Plans and trace verification

Assignments use layer-major order. `to_json` encodes one array per layer, with precision H/M/L followed by tier F/H, for example `{"layers":[["HF","MH"],["LH","LH","LH"]]}`. `to_csv` emits zero-based `layer,expert,precision,tier` rows with full enum names. `from_json` and `from_csv` accept these schemas against the same problem, check exact shape and budgets, and reject trailing records. CSV requires ordered rows and a final LF or CRLF. `diff` returns changed layer/expert coordinates and both assignments.

`TraceSampler` snapshots a plan and builds a cumulative distribution. `predicted()` gives analytic metrics. `sample(draws, seed)` reports the observed fast-hit rate and mean weighted distortion from independent draws. Successful scoring and sampling allocate no heap memory after setup. Solving and serialization allocate storage.

## Measured benchmark

Linux x86-64, GCC 13.3 Release, one warmup and median of five timed solves. The seeded workload uses 40 layers × 128 experts with rank-skewed traffic, 24/16/8 MiB footprints, an 8 MiB quantum, 24 GiB FastTier and 50 GiB HostTier. Two slots per layer reserve 1,920 MiB in FastTier. Times vary with the host.

| λ | Solver | ms | Experts/s | Distortion | Fast-hit rate | Objective |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Uniform | 0.238 | 21,536,313 | 0.695126 | 0.869002 | 0.695126 |
| 0 | Greedy | 4.574 | 1,119,458 | 0.114951 | 0.537685 | 0.114951 |
| 0 | Exact | 670.935 | 7,631 | 0.111536 | 0.655802 | 0.111536 |
| 0.15 | Uniform | 0.187 | 27,382,754 | 0.695126 | 0.869002 | 0.714776 |
| 0.15 | Greedy | 2.889 | 1,772,408 | 0.111896 | 0.648560 | 0.164612 |
| 0.15 | Exact | 12.658 | 404,496 | 0.112823 | 0.672084 | 0.162011 |

At λ = 0, exact DP reduced distortion by 83.95% versus uniform and 2.97% versus greedy. Placement ties at zero weight leave more DP states to explore. At λ = 0.15, DP accepted 0.83% more distortion than greedy for a 2.35 percentage point gain in hit rate. A million seeded draws for this DP plan yielded distortion 0.112642 and hit rate 0.672909.

The eight-weight exact sweep took 759.501 ms. Its endpoints ranged from (distortion 0.111536, hit rate 0.655802) at λ = 0 to (0.345063, 0.838584) at λ = 4. All eight plans used 24,576 MiB fast including reserve and 51,200 MiB host. The benchmark prints the complete table. Clang 18 Release agreed on the reported scores to six decimal places.
