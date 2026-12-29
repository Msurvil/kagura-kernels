# train-lora-rank-per-layer-dp

A standalone MIT C++20 library for assigning LoRA ranks to individual modules.
Choose one of `{0, 4, 8, 16, 32, 64}` per module to minimize the sum of residual
errors under a parameter **or** byte limit. Rank zero disables the adapter.
The library uses only the C++ standard library.

## Example

Link the CMake target `rank_dp`. This example mixes an empirical KL table with
a calibrated singular-value tail and produces ranks 8 and 4, spending exactly
86,016 parameters.

```cpp
#include "rank_dp/allocator.hpp"
#include "rank_dp/export.hpp"
#include "rank_dp/spectrum.hpp"
#include <array>
#include <iostream>

int main() {
    using namespace rank_dp;
    const std::array spectrum{2.0, 1.5, 1.0, 0.75, 0.5, 0.4, 0.3, 0.2};
    Allocator solver({
        {"layers.0.q", 4096, 4096, {8, 4, 2, 1, 0.5, 0.25}, 12},
        {"layers.0.v", 4096, 1024, tail_errors(spectrum, 0.25), 8}
    });
    Allocation out;
    solver.exact({Unit::parameters, 86016}, out);
    std::cout << to_json(solver.modules(), out.ranks) << '\n';
    std::cout << to_csv(solver.modules(), out.ranks);
}
```

Use `Unit::bytes` for VRAM. Each adapter costs `rank * (in_dim + out_dim)`
parameters and that count times `bytes_per_parameter` bytes. The default is 2.
Set the multiplier per module to include gradients, optimizer state and any
other per-parameter storage. Subtract fixed overhead from the budget first.
Both totals are reported in `out.cost`. Input order is preserved in `out.ranks`,
the JSON array and the CSV rows. Supply UTF-8 module names.

Dimensions and byte multipliers must be positive. The constructor checks that
even the all-64 totals fit in unsigned 64-bit integers. Supply six finite,
nonnegative, nonincreasing residuals per module in ascending rank order, ideally
with diminishing reduction per additional rank. Invalid inputs throw
`std::invalid_argument` and overflowing totals throw `std::overflow_error`.

## Estimating residuals

- `tail_errors(singular_values, scale)` sums squared singular values beyond
  each rank, multiplied by a nonnegative scale. Supply descending values.
  Missing tail entries count as zero.
- `exact_svd_errors(matrix, rows, cols, scale)` uses one-sided Jacobi rotations
  on a dense row-major residual. Nonconvergence throws `std::runtime_error`.
- `randomized_svd_errors(matrix, rows, cols, options, scale)` samples a column
  space of width 64 plus oversampling, applies power iterations and runs
  Jacobi on the projection. It adds the energy outside the projection to
  every tail. Defaults are seed 12345, eight extra columns and one iteration.
  It uses the full SVD when the sketch covers the shorter dimension.

The spectral objective measures squared Frobenius error. To approximate KL,
calibrate the scale against observations in the same units as the empirical
tables. The default scale is 1. The allocator optimizes the supplied additive
objective, which can differ from end-to-end model KL.

## Solvers and optimality

All methods take `(Budget, Allocation&)` and write the ranks, both costs and
summed error. An allocator owns its modules and scratch space. Use separate
instances for concurrent solves.

- `uniform` selects the best affordable shared rank, preferring lower ranks.
- `greedy` uses a max-heap of adjacent upgrades ordered by error reduction
  per parameter or byte. Earlier modules win ratio ties. Indivisible upgrades
  can leave budget unused, so it keeps uniform if that has less error or the
  same error at lower spend.
- `exact` uses multi-choice knapsack DP. It prefers lower spend on equal error,
  then the lower rank at the last differing module. Comparisons use double
  residuals in input order and integer costs. No convexity assumption is
  needed for optimality.

Let `g` be the GCD of rank-4 costs of modules with an affordable improvement.
All useful costs are multiples of `g`. Write `w(i,r)` for the cost divided by
`g` and `C = floor(limit / g)`. If the cheapest individual minima already fit,
the solver returns them directly. Otherwise initialize `D[0,0] = 0` and other
initial spends to infinity. For each module, compute

```text
D[i,b] = min over ranks r with w(i,r) <= b of
         D[i-1,b-w(i,r)] + err(i,r)
```

Every feasible prefix ends with one such choice. Replacing its earlier choices
by the best prefix at that exact spend cannot increase error. Induction gives
the optimum at every reachable spend, so minimizing the last row over
`0..C` and following stored choices gives a global optimum. Thus
`exact.error <= greedy.error <= uniform.error`.

For `N` modules the DP takes `O(6 N (C+1))` time, two rows of doubles and
`N (C+1)` bytes of choices. A large budget with a low GCD can exhaust memory.
For allocation-free repeated solves, resize `out.ranks` to `N` and call
`solver.prepare_exact(budget)` once, or warm up with one exact solve.
Larger grids may require more storage. SVD and serialization allocate separately.

## Build and verify

CMake 3.20 or newer and a C++20 compiler are required. The commands below
use this workspace's build scheduler. Outside this workspace omit
`oss-build-slot`. On multi-configuration generators select `--config Release`
for builds and `-C Release` for tests.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/rank_dp_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DRANK_DP_SANITIZE=ON -DRANK_DP_BUILD_BENCHMARK=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Eight CTests cover cost formulas, exhaustive optimality on 240 seeded
problems of up to six modules, greedy counterexamples, deterministic ties,
SVD parity, export escaping, hot-path allocations and boundary conditions.

## Benchmark

`rank_dp_bench` generates 40 layers of q, k, v, o, gate, up and down projections
with hidden width 4096, key/value width 1024 and expanded width 11008. Seed
149 drives 96-value synthetic spectra and 8 or 16 bytes per parameter.
Each limit equals the cost of uniform rank 8. Times are median milliseconds
per solve over nine warmed batches of 1000 uniform, 100 greedy or one exact
solve. Input generation, initial allocation and SVD are outside the timings.
Reduction compares with rank zero. The last column compares with uniform.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release. The limits were
23,019,520 parameters and 276,709,376 bytes.

| Budget | Solver | ms/solve | Modules/s | Spent | Residual | Reduction | vs uniform |
|---|---|---:|---:|---:|---:|---:|---:|
| Parameters | Uniform | 0.000664 | 421,966,999 | 23,019,520 | 717.79770 | 78.416% | 0.000% |
| Parameters | Greedy | 0.020393 | 13,729,952 | 23,000,064 | 496.94285 | 85.057% | 30.768% |
| Parameters | Exact | 38.827333 | 7,211 | 23,018,496 | 496.68989 | 85.065% | 30.804% |
| Bytes | Uniform | 0.000588 | 476,222,872 | 276,709,376 | 717.79770 | 78.416% | 0.000% |
| Bytes | Greedy | 0.018418 | 15,202,536 | 276,692,992 | 477.42671 | 85.644% | 33.487% |
| Bytes | Exact | 58.571688 | 4,780 | 276,692,992 | 477.42671 | 85.644% | 33.487% |

On this workload greedy matched the byte optimum and finished within 0.1%
of the optimal parameter-budget error. The strict gap in `test_greedy`
illustrates why that closeness cannot be assumed on other inputs.
