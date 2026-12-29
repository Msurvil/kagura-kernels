# draft-tree-mask-pos-builder

A standalone MIT-licensed C++20 library for speculative decoding with 1–64 nodes.
Construction, mask expansion, presets and verification use fixed storage and
require only the standard library.

## Example

Link the CMake target `draft_tree::draft_tree` after adding this directory with
`add_subdirectory`. The tree owns a copy of the inputs.

```cpp
#include <draft_tree/tree.hpp>

int main() {
    using namespace draft_tree;
    const Parent parents[]{-1, 0, 0, 1, 2};
    const Token tokens[]{10, 20, 30, 40, 50};
    const Token targets[]{30, 40, 50, 90, 99};
    const Slot slots[]{5, 9, 17, 4, 8};
    Tree tree;
    if (tree.build(parents, tokens, 100) != Error::none) return 1;

    // Node 4 sees nodes 0, 2 and 4. Its position is 100 + 2.
    if (tree.causal_mask()[4] != 0b10101 || tree.position_ids()[4] != 102) return 2;
    const auto path = tree.extract_accepted_path(targets, slots);
    if (path.error != Error::none || path.count != 3) return 3;
    // Accepted IDs [0, 2, 4], tokens [10, 30, 50], KV sources [5, 17, 8].
    return path.bonus_token == 99 ? 0 : 4;
}
```

## Topology and verification

- Supply equal-length arrays of signed 32-bit parents and token IDs. Only node
  zero has parent `-1`. Every other parent must satisfy `0 <= parent[i] < i`,
  so following links always reaches the root. Failed builds preserve the
  previous tree. Refresh views after a successful rebuild.
- Bit `j` of `causal_mask()[i]` is set exactly when `j` occurs in
  `parent_chain(i)`, ordered from root through `i`. An out-of-range chain is empty.
  `depths()` and `position_offsets()` share the same zero-based depths.
  `position_ids()` adds the signed 64-bit base and reports overflow at build time.
- Pass at least `N*N` contiguous elements to `expand_mask` or
  `expand_additive_mask`. At row-major index `i*N+j`, visibility is `true`
  or `+0.0f` and a blocked key is `false` or negative infinity. Short buffers
  are rejected before any writes.
- Supply one target prediction **after each node**, including leaves.
  The root counts as accepted by default. To verify it too, call
  `extract_accepted_path(targets, slots, root_prediction)`. A mismatch
  returns zero accepted nodes and the root prediction as the bonus.
- A child matches if its parent matched and the parent's prediction equals
  the child's token. All matching siblings remain eligible. The deepest match
  wins, with ties resolved by the lowest terminal ID. Its prediction is the
  bonus. Read the first `count` entries of each result array. Gather draft
  KV slots in that order, using node IDs when the optional N-slot map is
  omitted. The bonus has no draft slot.

Masks and positions take O(N) work. Materializing chains copies one byte per
ancestor into a 2,080-byte triangular table. Verification takes O(N) time,
and dense expansion takes O(N²).

## Presets

Include `<draft_tree/presets.hpp>`. Each function in `draft_tree::presets`
takes a destination `Tree&` first and an optional base position last.

| Function | Inputs and ordering |
| --- | --- |
| `chain` | Defaults to five nodes with token IDs 0–4. Pass a token span to customize it. |
| `binary` | A token span in breadth-first order, filling the last level from the left. |
| `medusa` | A root token and one nonempty `Head` span of top-k tokens per depth. Every parent gets all k children in rank order. Oversized trees are rejected. |
| `eagle` | An ordered tree of up to 64 `Proposal{parent, token, probability}` entries and a node budget including the root. Root probability is 1 and conditional probabilities are in [0, 1]. |

Eagle pruning ranks the entire proposal pool by cumulative log probability.
Equal scores favor earlier input IDs, so every selected ancestor stays in the
tree. Surviving nodes retain input order with parent IDs renumbered.

## Build and test

Use CMake 3.21+ and a C++20 compiler. The commands use this workspace's
`oss-build-slot` wrapper. Omit that prefix on standalone machines.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DDRAFT_TREE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/tree_mask_bench
```

The sanitizer option enables ASan and UBSan on GCC or Clang. For MSVC 19.44
omit the compiler override, build with `--config Release` and pass `-C Release` to CTest.
The nine tests include exhaustive validation through six nodes, 12,800
comparisons against recursive traversal on 6,400 seeded trees, bit-exact
mask checks, 64-node boundaries and a C++ allocation counter.

## Benchmark

The benchmark reuses one tree, builds from precomputed binary parents and
cycles verification through all leaves. Build time includes validation,
mask words, positions and chains. Dense expansion is excluded. Combined
latency is timed directly. Each column uses the median of nine rounds of
100,000 trees after 10,000 warmups.

Measured on Linux x86-64 with a Ryzen 7 5800X and GCC 13.3.0 in Release mode.
Throughput uses the combined timing. The run produced checksum `7817259497705816`.

| Nodes | Build ns/tree | Extract ns/tree | Combined ns/tree | Million trees/s |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 19.13 | 31.39 | 49.93 | 20.03 |
| 16 | 67.72 | 37.59 | 120.66 | 8.29 |
| 32 | 135.69 | 46.44 | 199.88 | 5.00 |
| 64 | 270.60 | 60.99 | 324.24 | 3.08 |
