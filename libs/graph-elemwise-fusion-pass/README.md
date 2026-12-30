# graph-elemwise-fusion-pass

A standalone C++20 planner for fusing elementwise operations in a compute DAG.
It returns ordered groups, immediate dominators and postdominators, and value
lifetimes for static buffer planning. It uses only the standard library.

## Example

Link the CMake target `gef::fusion` after adding this directory with
`add_subdirectory`. The example schedules the input alone, fuses the two
branches and their join, then runs the barrier.

```cpp
#include <gef/planner.hpp>
#include <cstdio>

int main() {
    using gef::Kind;
    const gef::Node nodes[]{{Kind::input}, {}, {}, {}, {Kind::barrier}};
    const gef::Edge edges[]{{0, 1}, {0, 2}, {1, 3}, {2, 3}, {3, 4}};
    gef::Planner planner(5, 5);
    const auto plan = planner.plan(nodes, edges);
    if (plan.status != gef::Status::ok) return 1;
    for (gef::Id g = 0; g < plan.group_count(); ++g) {
        for (auto v : plan.members(g)) std::printf(" %u", v);
        std::puts("");
    }
    return 0;
}
```

## Contract

- Node IDs are zero-based array indices. Each edge points from a producer to a
  consumer. IDs need no topological ordering. Repeated edges are valid. Edge
  permutations give the same schedule. Keep operand order in the caller's IR.
- Mark pure, lane-independent operations as `Kind::elementwise`. Give them equal
  `domain` keys only when iteration space and layout are compatible. Inputs and
  barriers stay in singleton groups. Include all ordering dependencies as edges.
- `Options` enables vertical and horizontal fusion by default and caps each group
  at 64 nodes. Use 1 to disable merging or `gef::none` to lift the cap.
- Construct one planner per concurrent call with maximum node and edge counts
  below `gef::none`. Construction allocates linear workspace. Each `plan()` is
  allocation-free and invalidates earlier views. Check `status` before use.
  Overflowing capacity, a zero cap, invalid kinds or endpoints, edges into
  inputs, and cycles return errors with empty views. An empty graph is valid.
- Run groups by increasing ID and operations in `members(g)` order. The flattened
  schedule is `order` with group boundaries in `offsets`. The inverse map is
  `group_of`. A value with `last_use[v] == gef::none` can stay local. Otherwise
  retain it through group `last_use[v]` inclusive. Sinks and values marked
  `output` survive the schedule and have last use equal to `group_count()`.

## Fusion and cycle safety

Forward and reverse topological sweeps find immediate dominators (`idom`) and
postdominators (`ipdom`) by intersecting tree paths. A virtual entry connects
all sources and a virtual exit joins all sinks. Both use `gef::none`.

For each operation, the greedy pass first tries a direct producer group
containing the immediate dominator, then producers postdominated immediately
by the operation, then other producers. Horizontal fusion considers independent
siblings with the same immediate dominator. Siblings under the virtual entry
must share an operand.

Appending a node to a group adds dependencies from its other producer groups.
If the target already reaches one of them, the merge would close a cycle.
A backward search checks the current group graph, including earlier merges.
For a safe merge, the planner moves any required predecessors ahead of the
target while preserving their relative order. Dense graphs and large sibling
sets can require repeated searches. The pass makes no optimality guarantee.

## Build and verify

Use CMake 3.21 or later and a C++20 compiler. These commands use a single-config
generator. With a multi-config generator, pass `--config Release` to the build
and `-C Release` to CTest. The sanitizer option supports GCC and Clang on Linux.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/fusion_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGEF_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

The nine tests include all 32,768 forward-edge patterns on six nodes, numerical
parity on 250 seeded DAGs, allocation counting, and a 50,000-node chain.

## Benchmark

`bench/fusion.cpp` generates 2,000 nodes and 2,790 edges with seed 20261229,
including joins, long-range dependencies, barriers and two domains. After
validation and 50 warmups it times 501 full planning calls. Graph generation
and workspace allocation are outside the timer. Throughput uses mean latency.

One Release run on Linux x86-64 with GCC 13.3 and a Ryzen 7 5800X produced
369 groups from 1,577 vertical and 54 horizontal merges (checksum 70388).

| Mean | Median | p95 | Graphs/s | Million nodes/s |
| ---: | ---: | ---: | ---: | ---: |
| 0.3076 ms | 0.3081 ms | 0.3125 ms | 3,251 | 6.50 |

The median met the 2 ms target on this workload. Timing depends on the graph,
processor and system load.

## License

[MIT](LICENSE)
