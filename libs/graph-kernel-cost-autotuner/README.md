# graph-kernel-cost-autotuner

A standalone C++20 library for choosing a kernel's row tile, column tile and
unroll factor offline. Supply a deterministic cost model or a table of recorded
costs. Both selectors use caller-owned storage and allocate no heap memory during
valid setup or search. The library needs only the C++ standard library.

## Scoring a table

Link the CMake target `gkca::gkca` after adding this directory with
`add_subdirectory`. The grid visits unroll values fastest, then column tiles,
then row tiles.

```cpp
#include <gkca/search.hpp>

int main() {
    constexpr std::uint32_t m[]{8, 16}, n[]{16, 32}, u[]{1, 2, 4};
    constexpr gkca::Cost ticks[]{80, 60, 55, 70, 50, 52, 72, 59, 51, 52, 40, 44};
    const gkca::Grid grid(m, n, u);
    gkca::Arm arms[2];
    gkca::Search search(grid, grid.size(), gkca::Bandit{arms, 42, 10});
    while (auto index = search.next_index()) {
        search.observe(ticks[*index]);
    }
    const auto best = search.result().best;
    return best && best->cost == 40 ? 0 : 1;
}
```

For a model, use `search.run(evaluate)` with a callable taking a
`gkca::Schedule` and returning `gkca::Cost` or `std::optional<gkca::Cost>`.
The stepwise equivalent passes `*search.next()` to the model. Both queries
stay on the same point until `observe` consumes it. A thrown model exception
leaves the point pending.

- Costs are unsigned 32-bit ticks. Lower wins, with ties broken by the lowest
  flat index. Use `std::nullopt` for infeasible schedules. They consume budget
  and count as maximum cost for arm scoring, but cannot win.
- Supply nonempty, strictly increasing positive axes with at most
  `UINT32_MAX` combinations. Keep the axes alive and unchanged, and reserve
  the workspace exclusively for each active search. Invalid grids, starting
  indices and undersized workspaces throw `std::invalid_argument`.
- `result()` reports evaluations, stop reason and the optional winner with
  its one-based discovery evaluation. A zero budget or no feasible observation
  leaves the winner empty. Exhausting the grid takes precedence over reaching
  the budget. Each configuration is scored at most once.

## Choosing a policy

**Coordinate descent** uses `gkca::CoordinateDescent{visited, start}` with one
`std::uint8_t` per grid point and a zero-based starting index (default 0).
It scans complete lines in row, column, unroll order. Three consecutive
unchanged lines end the search at a coordinate minimum. Joint improvements
can be missed, and an infeasible start may have no feasible neighbor.

**Bandit** uses `gkca::Bandit{arms, seed, exploration}` with one arm per row
tile. Seeded coprime strides permute the initial rows and each row's remaining
choices. After one pull per row, the search picks the lowest score among
unexhausted rows, breaking ties by row index. With `t` total observations and
`p` pulls of a row, the score is
`mean_cost - exploration * sqrt(ceil(log2(t + 1)) / p)`. The mean and square
root are rounded down to 16 fractional bits. Set exploration in cost ticks,
or use zero for greedy selection after the initial pulls. A budget of
`grid.size()` guarantees the global best feasible point.

## Build and verify

The commands use the workspace's optional `oss-build-slot` wrapper. Omit
that prefix on other hosts. For multi-configuration builds, select
`--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/gkca_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGKCA_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

## Convergence benchmark

`bench/convergence.cpp` exhaustively scores 1,152 schedules for a synthetic
fused map and row reduction. Its model charges for padded tiles, loop control
and working-set pressure. Each of 64 draws from seed 2026 selects a starting
index modulo the grid size and serves as a bandit seed. Only the harness knows
the optimum. It stops each trial at the first optimal cost or search completion.

Measured on Linux x86-64 with GCC 13.3 in Release mode. Mean and p95 count
evaluations on successful trials. The cost gap averages the relative excess
over the optimum across **all** trials. Timings cover setup and scoring over
32 repeats of each trial, excluding the exhaustive scan. Wall time varies by
host. Throughput counts millions of modeled evaluations per second.

| Shape | Selector | Hits | Mean | p95 | Mean gap | µs/run | Meval/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 768 × 768 | Coordinate | 64/64 | 32.98 | 49 | 0% | 1.010 | 32.650 |
| 768 × 768 | Bandit | 64/64 | 260.45 | 495 | 0% | 25.751 | 10.114 |
| 997 × 1531 | Coordinate | 44/64 | 30.23 | 36 | 0.4749% | 1.036 | 34.922 |
| 997 × 1531 | Bandit | 64/64 | 320.97 | 547 | 0% | 30.548 | 10.507 |

The optimal schedules were `(12, 48, 4)` at 5,210,112 ticks and
`(10, 48, 4)` at 13,632,000 ticks, respectively. These ticks describe the
synthetic model. Use a workload-specific table to select for measured latency.

## License

[MIT](LICENSE)
