# graph-layout-prop-solver

Choose row-major, column-major, or blocked-tile layouts for a compute DAG with
an exact C++20 dynamic program. The library uses only the standard library.
It returns the layouts and the cost of the conversions a runtime would insert.

## Example

Three producers feed a join. Matching the two row-major producers minimizes
transpose count. Matching the column-major producer minimizes bytes.

```cpp
#include <glp/solver.hpp>
#include <array>
#include <cassert>

int main() {
    using A = glp::Allowed;
    const std::array nodes{A::column, A::row, A::row, A::all};
    const glp::Edge edges[]{{0, 3, 1024}, {1, 3, 32}, {2, 3, 64}};
    const glp::Plan plan(nodes, edges);
    glp::Workspace work(plan);
    std::array<glp::Layout, 4> layout{};

    auto cost = plan.solve(layout, work);
    assert(layout[3] == glp::Layout::row);
    assert(cost.transposes == 1 && cost.bytes == 1024);

    cost = plan.solve(layout, work, glp::Objective::bytes);
    assert(layout[3] == glp::Layout::column);
    assert(cost.transposes == 2 && cost.bytes == 96);
    return 0;
}
```

## Graph and cost model

- Number nodes in topological order. Edges may arrive in any order and must
  satisfy `from < to < nodes.size()`. Empty and disconnected graphs are valid.
- One layout applies to all ports of a node. Use a single mask to pin a layout,
  combine options with `A::row | A::blocked`, or allow all three with `A::all`.
  All blocked nodes share one caller-defined tile format.
- Each edge with different endpoint layouts adds one transpose and its supplied
  payload bytes. Parallel edges count separately. A mismatch on a zero-byte
  edge still counts once. Summed input edge bytes must fit in `uint64_t`.
- `Objective::transposes` minimizes count, then bytes. `Objective::bytes`
  reverses that priority. Exact ties keep the first transition in ascending
  state order, trying row, column, then blocked within each state.

## How it scales

The frontier contains earlier producers with unprocessed consumers. A state
encodes each flexible producer's layout as a digit with two or three possible
values. Fixed layouts need no digit. At each node the solver scores incoming
edges once per candidate, drops producers at their last use, and retains the
cheapest path to each resulting state. Paths with the same state have identical
future choices and costs. A backward pass recovers the winning layouts.

For `N` nodes, `E` edges and peak state count `S`, solving takes
`O((N + E) S)` time. A chain needs at most three states. With `w` flexible
producers live together, the peak can reach `3^w`. A topological order that
finishes consumers early can reduce this cost.

`Plan` owns the prepared graph. `Workspace` allocates two arrays of
`plan.peak_states()` costs and `plan.trace_entries()` decisions. Successful
solves allocate nothing. Share a plan between threads with separate workspaces
and output buffers. The output length must equal `plan.node_count()`.

Pass `glp::Limits{max_states, max_trace_entries}` as the third plan argument
to change the defaults of 262,144 states and 4,194,304 decisions. Exceeding
either limit or supplying undersized workspace throws `std::length_error`.
Invalid masks, edges, objectives, output lengths or a zero state limit throw
`std::invalid_argument`. Excess total bytes throw `std::overflow_error`.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. For embedding, use `add_subdirectory`
and link `glp::graph_layout`. The tests and benchmark default to off when
embedded. No GPU toolchain is required. In the repository's managed build
environment, prefix each build and CTest command below with `oss-build-slot`.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel --output-on-failure -j1
./build-rel/layout_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGLP_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan --output-on-failure -j1
```

The combined sanitizer option supports GCC and Clang on Linux. For a
multi-configuration Windows build, select `--config Release` at build time
and `-C Release` with CTest. The nine tests include exhaustive comparisons on
1,000 seeded DAGs and allocation counting over 1,000 repeated solves.

## Benchmark

`layout_bench` uses a seeded chain with skip connections and tensor payloads
from 64 KiB to 4 MiB. The naive baseline chooses the first allowed layout
in row, column, blocked order independently at each node. Byte reduction is
`100 × (1 − solver bytes / naive bytes)`. Counts and bytes describe the layout
plan. Timing measures the CPU solver including reconstruction, with preparation
and allocation excluded.

One single-threaded Linux x86-64 Release run with GCC 13.3 used seed 24301,
4,096 nodes, 5,452 edges and 36 peak states. Each objective ran 10 warmups
and 500 timed solves. Latency is the mean per solve. Timing varies by host.

| Selection | Transposes | Transpose bytes | Bytes saved | µs/solve | Million nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 2,180 | 2,566,914,048 | 0% | — | — |
| Fewest edges | 1,277 | 1,145,634,816 | 55.37% | 312.04 | 13.13 |
| Fewest bytes | 1,416 | 963,575,808 | 62.46% | 293.50 | 13.96 |

## License

[MIT](LICENSE)
