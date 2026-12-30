# graph-stream-barrier-min

`graph-stream-barrier-min` is a standalone C++20 library for pruning redundant
dependencies in a compute graph and assigning operations to a fixed set of
execution streams. It uses transitive reduction to retain the reachability of a
DAG while removing direct edges that are already implied by another path. A
deterministic stream pass then places operations on balanced streams and applies
local event-count refinements. Each remaining reduced edge that crosses streams
is represented by one `SyncEvent`.

## Highlights

- Zero external libraries, CUDA tools, or runtime dependencies.
- Portable C++20 headers and sources for Linux and Windows.
- Stable insertion-order traversal and deterministic assignments.
- Reusable `Workspace` and `Plan` storage for allocation-free repeated planning.
- Explicit statuses for invalid options, cyclic graphs, and missing capacity.

## Basic use

```cpp
#include "graph_stream_barrier_min/barrier_minimizer.hpp"

using namespace graph_stream_barrier_min;

Dag graph;
const OperationId source = graph.add_operation("source");
const OperationId sink = graph.add_operation("sink");
graph.add_dependency(source, sink);

Workspace workspace;
workspace.reserve(graph.operation_count(), 2);
Plan result;
result.reserve(graph.operation_count(), graph.dependency_count());

PlanOptions options;
options.stream_count = 2;
options.use_all_streams = true;
options.refinement_rounds = 4;

const PlanStatus status =
    BarrierMinimizer{}.plan(graph, options, workspace, result);
```

`result.reduced_dependencies()` contains the transitive reduction. The stream
for operation `id` is `result.stream_of()[id]`. `result.events()` lists the
cross-stream reduced dependencies. `event_reduction_ratio()` compares that list
with cross-stream edges in the original graph under the same assignment. A graph
with no original cross-stream edges reports a ratio of zero.

Call `Workspace::reserve` and `Plan::reserve` once for the largest expected
graph. A planning call returns `insufficient_workspace` when those capacities
are too small, allowing real-time callers to grow storage outside the hot path.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
./build-rel/graph_stream_barrier_min_bench
```

The sanitizer configuration enables AddressSanitizer and UndefinedBehaviorSanitizer
on supported compilers.

## Reproducible benchmark

The benchmark creates a 2,048-operation DAG with deterministic seed `0x4A17B29`,
up to seven sampled predecessors per operation, and four streams. A Release run
on the reference build produced the following measured output. Hardware and
system load affect timing, while the graph and reduction counts remain fixed.

```text
nodes=2048 dependencies=14186 streams=4 seed=77691689
reduced_dependencies=7446
original_cross_stream_events=174
remaining_cross_stream_events=4
event_reduction_ratio=0.9770
latency_average_us=116771.3000
latency_minimum_us=115497
throughput_plans_per_second=8.5637
```

The latency values are one Release run on the development host. The executable
prints all values in a stable, machine-readable form so a new run can be compared
without changing the graph seed.

## License

This project is provided under the MIT license in `LICENSE`.
