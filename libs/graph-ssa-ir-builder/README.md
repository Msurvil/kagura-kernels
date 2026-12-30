# graph-ssa-ir-builder

A standalone C++20 library for building, checking and serializing typed tensor DAGs.
Each node defines one SSA value. The graph stores metadata only, so planning a
large tensor never allocates its payload. MIT licensed. No external dependencies.

## Example

```cpp
#include <graph_ssa/graph.hpp>
#include <iostream>

int main() {
    namespace ir = graph_ssa;
    ir::Graph graph;
    graph.reserve(5, 1);
    auto x = graph.input({ir::DType::f32, {2, 3}});
    auto w = graph.input({ir::DType::f32, {3, 4}});
    auto product = graph.matmul(x, w);
    auto bias = graph.input({ir::DType::f32, {4}});
    graph.output(graph.add(product, bias));

    ir::verify(graph.view());
    std::cout << ir::serialize(graph.view());
    return 0;
}
```

```text
graph-ssa 1
%0 = input() : f32[2,3]
%1 = input() : f32[3,4]
%2 = input() : f32[4]
%3 = matmul(%0,%1) : f32[2,4]
%4 = add(%3,%2) : f32[2,4]
return(%4)
```

## Graph contract

- A `Value` is a graph-local node index. `Value{}` indicates an absent operand.
  Use indices only with their original graph, until `clear()`. Reacquire views
  and node references after mutation. Outputs preserve order and duplicates.
- `TensorType` owns up to eight unsigned 64-bit dimensions. An empty shape is a
  scalar. A zero extent makes the element count zero. Types are `i8`, `i32`,
  `i64`, `f16`, `f32` and `f64`. Both element and byte counts must fit in 64 bits.
- `add` and `mul` broadcast matching or singleton axes from the right.
  `matmul` maps `[m,k]` and `[k,n]` to `[m,n]`. Binary operands must have equal
  dtypes. `relu` preserves the type, `cast` preserves the shape, and `reshape`
  preserves the dtype and element count.
- Invalid indices throw `std::out_of_range`, size overflow throws
  `std::overflow_error`, and invalid signatures, ordering or cycles throw
  `std::invalid_argument`. Failed builder operations leave definitions intact.

## Verification and canonical text

`GraphView{nodes, outputs}` also accepts spans over caller-owned arrays.
`check_types(view)` checks references, arity and metadata. `verify(view)`
additionally requires definitions before uses. For unordered definitions,
`Workspace::topological_sort(view)` checks types and finds an order or rejects
a cycle, including in disconnected components. It uses an explicit stack,
linear time in nodes, edges and outputs, and linear scratch space in nodes.
The returned span is valid until workspace reuse or destruction.

Serialization numbers positional inputs first in storage order, then visits
outputs in order, emitting dependencies left to right before each user.
Remaining definitions are visited in storage order. This preserves unused
nodes and makes output-reachable expressions independent of their original IDs.
The format uses decimal integers, ASCII and LF line endings.

For allocation-free reuse, call `graph.reserve(nodes, outputs)` and
`workspace.reserve(nodes)` once, then `graph.clear()` between builds. For
`workspace.serialize(view, text)`, also reserve enough bytes in the destination
string. The free `serialize(view)` helper owns its temporary workspace.

## Build and test

Use CMake 3.21 or newer. To embed the library, use `add_subdirectory` and link
`graph_ssa::graph_ssa`. The commands below use this workspace's build queue.
Omit the `oss-build-slot` prefix elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_dag

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGRAPH_SSA_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For MSVC multi-configuration builds, add `--config Release` when building and
`-C Release` when testing. The sanitizer option requires GCC or Clang on Linux.

## Benchmark

`bench_dag` generates a 10,000-node DAG from 16 inputs of type `f32[8,64]`.
For each remaining node, a seeded `std::mt19937` (1729) selects two earlier
values and either addition or multiplication. All sinks become outputs.
Generation and capacity reservation are outside the timed region. Each trial
clears and rebuilds the graph, then runs the checked topological sort.
The benchmark runs five warmups and 101 timed samples, then validates the
final order. Throughput uses median latency. Combined latency is measured
per trial.

One Release run on Linux x86-64, Ryzen 7 5800X, GCC 13.3.0 produced 19,968
operand edges and 3,385 outputs. Timings depend on the host and system load.

| Phase | Median (µs) | p95 (µs) | Million nodes/s |
| --- | ---: | ---: | ---: |
| Build | 234.84 | 247.14 | 42.58 |
| Topological sort with type checks | 410.60 | 425.52 | 24.35 |
| Build and sort | 644.63 | 660.61 | 15.51 |
