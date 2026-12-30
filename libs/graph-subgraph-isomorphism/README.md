# graph-subgraph-isomorphism

Find typed, directed subgraphs in compute graph IR for fused-kernel selection.
The MIT-licensed C++20 library uses only the standard library. It returns node
mappings so the caller can check kernel-specific constraints and rewrite the IR.

## Example

Link `gsi::gsi` after adding this directory with CMake's `add_subdirectory`.
Here the only match for the multiply, bias add and activation is `{1, 2, 3}`.

```cpp
#include <gsi/matcher.hpp>
#include <array>

int main() {
    constexpr gsi::Node input{0, 16}, mul{1, 16}, add{2, 16}, act{3, 16};
    const gsi::Graph host({input, mul, add, act},
                          {{0, 1}, {1, 2}, {0, 2, 1}, {2, 3}});
    const gsi::Graph pattern({mul, add, act}, {{0, 1}, {1, 2}});
    gsi::Matcher matcher(host.size(), pattern.size());
    std::array<gsi::NodeId, 3> match{};
    const auto found = matcher.for_each(host, pattern, [&](gsi::Mapping ids) {
        match = {ids[0], ids[1], ids[2]};
        return false; // Stop after saving this mapping.
    }, {.closed_intermediates = true});
    return found == 1 && match[0] == 1 && match[1] == 2 && match[2] == 3 ? 0 : 1;
}
```

## Matching rules

- Graphs copy node and edge lists. Node IDs are zero-based positions. Each
  `Node{op, dtype}` uses caller-defined 32-bit codes. Either pattern field can
  be `gsi::any_type` (`UINT32_MAX`). Hosts must have concrete types.
- `Edge{from, to, port}` labels a directed use with an exact input port
  (default 0). Loops, cycles, repeated edges and disconnected patterns work.
  Parallel edges require matching multiplicity and never multiply the result count.
- Each mapping is injective. Distinct assignments of symmetric nodes count
  separately. The empty pattern has one mapping. The visitor receives a temporary
  span indexed by pattern ID. Return true to continue. Both `for_each` and
  `count(host, pattern, options)` return the number visited, capped by
  `options.limit` (default `SIZE_MAX`).
- Default matching permits extra edges. `induced` requires exact edges **between
  mapped nodes**. `closed_intermediates` requires every outgoing use of a
  pattern non-sink to be represented. A sink may feed external consumers.
  Check shapes, side effects and overlapping matches before replacing nodes.
- Set `options.anchor = gsi::Anchor{pattern_id, host_id}` to start at a known
  operator. Invalid IDs throw `std::out_of_range`, host wildcards throw
  `std::invalid_argument`, and exceeded capacities throw `std::length_error`.
  Node counts and capacities must be below `UINT32_MAX`.

The VF2-style search orders the pattern frontier by links to already chosen
nodes, type rarity and degree. It tries the shortest available type or neighbor
list and checks both edge directions and unused neighbor counts. Sorted indexes
make traversal deterministic across input edge orders. Planning takes
`O(P² + P log H + Eₚ)` time for P pattern nodes, H host nodes and Eₚ pattern
edges. Enumeration can be exponential.

Size a matcher once for the largest host and pattern. Its explicit stack and
maps use `O(H + P)` space. Valid searches allocate no heap memory in the
library. Keep graphs unchanged during a search. Use a separate matcher per
concurrent search. Reentry throws `std::logic_error`. Visitor exceptions
propagate and the matcher remains reusable.

## Build and verify

Use CMake 3.21 or newer. The commands below use this workspace's build
scheduler. Omit `oss-build-slot` on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/gsi_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGSI_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For MSVC 19.44 use `--config Release` when building and `-C Release` with CTest.
The combined sanitizer option targets GCC and Clang. The nine tests include
an exhaustive injection oracle on 500 seeded graph pairs, a 2,048-node chain,
and an allocation counter covering first and repeated searches.

## Benchmark

`bench/match_rate.cpp` generates 4,096 blocks with seed 20261229. The host
has 16,383 nodes and 19,163 edges. Fifty templates combine five producer ops,
five activations and two dtypes in chains, residuals and branch joins. Ten
have a mismatched operand port. An untimed sweep checks each expected count.
Timing includes planning and full enumeration with closed intermediates for
1,024 sweeps. Graph and workspace construction are excluded.

Median of three single-threaded Release runs on Linux x86-64, Ryzen 7 5800X,
GCC 13.3. Each run found 3,241 mappings per sweep and 3,318,784 in total.

| Template hit rate | Searches/s | Mappings/s | Mean latency per template |
| ---: | ---: | ---: | ---: |
| 40/50 (80%) | 41,875.70 | 2,714,383.06 | 23.88 µs |
