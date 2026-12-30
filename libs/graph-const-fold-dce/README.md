# graph-const-fold-dce

A standalone MIT-licensed C++20 library for folding scalar and shape expressions
and removing unreachable nodes in a pure compute graph. It uses only the standard
library. Both optimization APIs use caller-provided scratch space and allocate
nothing during a pass.

## Example

The width is known even when the batch dimension is dynamic. The result below
is a single integer constant. The tensor and its shape query drop out of the graph.

```cpp
#include <gcfd/optimize.hpp>

constexpr bool known_width() {
    using namespace gcfd;
    Node nodes[]{Node::tensor({2, {dynamic_dim, 64}}), {Op::shape_of, 0},
                 Node::i64(-1), {Op::dim, 1, 2}};
    Id outputs[]{3};
    Scratch work[4]{};
    GraphView graph{nodes, outputs};
    const auto result = gcfd::optimize(graph, work);
    return result.error == Error::ok && graph.nodes.size() == 1 &&
           outputs[0] == 0 && nodes[0].op == Op::const_i64 && nodes[0].integer == 64;
}
static_assert(known_width());
```

For a growable graph, use `Graph g`, append nodes with `g.add(node)` and put
the returned IDs in `g.outputs` for any results to retain. Create
`std::vector<gcfd::Scratch> work(g.nodes.size())` and call `gcfd::optimize(g, work)`.
The owning overload shrinks the node vector. The view overload shortens its
node span to the retained prefix. Keep nodes, outputs and scratch storage disjoint.

## Graph contract

- IDs are zero-based node positions. Each operand must refer to an earlier node.
  Only outputs are roots. Their order and duplicates survive compaction. An
  empty output list removes everything. Model only pure, side-effect-free work.
- `add`, `sub`, `mul` and `div` take two signed 64-bit integers or two binary64
  values. Integer division truncates toward zero. Integer overflow, zero divisors
  and nonfinite operands or results prevent folding. Use default nontrapping
  floating-point semantics. C++ constant evaluation requires representable
  floating-point intermediates.
- Shapes have rank 0 through 8 and nonnegative dimensions. Tensor inputs may
  mark unknown extents with `dynamic_dim` (−1). `shape_of`, `singleton` and
  `concat` produce shapes. `rank`, `dim` and `numel` consume them. Negative
  axes count from the end. Out-of-range axes stay unevaluated. An empty shape
  has one element, and a zero extent forces the element count to zero.
- `select(condition, yes, no)` uses an integer condition, with zero choosing
  `no`. Branches must agree in type and rank. Known conditions and identical
  input IDs bypass the selection. Otherwise matching dimensions propagate.
- Validation covers dead nodes too. On failure, `Result::error` describes the
  problem and `index` identifies the offending node or output when applicable.
  Nodes and outputs stay unchanged. Scratch contents are unspecified on failure.

One forward scan resolves operands before their users. A reverse scan marks
live dependencies, then stable compaction rewrites all IDs. On success,
`work[old_id].mapped` gives the retained representative or `gcfd::none`.
The `folded` and `bypassed` counts include work later removed by DCE.
With bounded rank and arity, time is linear in nodes plus outputs and scratch
space is one entry per original node. A second call reports no changes.

## Build and verify

Use CMake 3.21 or newer and a C++20 compiler. The `oss-build-slot` prefix
limits concurrent jobs in this workspace and can be omitted on standalone hosts.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/gcfd_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGCFD_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For integration use `add_subdirectory(graph-const-fold-dce)` and link
`gcfd::gcfd`. Tests and benchmarks default to off as a subdirectory.
Combined ASan and UBSan builds target Linux. For multi-configuration generators
select `--config Release` when building and `-C Release` when testing.

## Fixed-point benchmark

Each graph combines partial shapes, scalar arithmetic, shared branches and
unused expressions. The generator resets its seed to 20261229 for each size.
Every sample starts with a fresh copy and times optimization through the first
unchanged pass. Generation, copying and workspace allocation are excluded.
Throughput divides original node count by median elapsed time.

Measured on x86-64 Linux, Ryzen 7 5800X, GCC 13.3 Release, one thread,
three warmups and 31 timed samples per size. Timings vary by machine.

| Input nodes | Live | Passes | Folded | Bypassed | Removed | Median µs | p95 µs | Mnodes/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 534 | 2 | 660 | 128 | 1,514 | 25.60 | 25.96 | 80.00 |
| 32,768 | 8,672 | 2 | 10,704 | 2,048 | 24,096 | 491.89 | 527.14 | 66.62 |
| 262,144 | 67,618 | 2 | 85,953 | 16,384 | 194,526 | 6,596.90 | 6,853.27 | 39.74 |
