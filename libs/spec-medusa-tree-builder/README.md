# spec-medusa-tree-builder

A standalone MIT-licensed C++20 library for speculative decoding. It builds an optimal draft tree from a depth-by-rank probability table and packs the topology and ancestor mask into caller-owned buffers. Only the C++ standard library is required.

## Use

Add this directory with CMake's `add_subdirectory` and link `spec_medusa::tree_builder`.

```cpp
#include <spec_medusa_tree_builder/tree_builder.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace spec_medusa;
    const Probabilities p{{0.70, 0.20}, {0.60, 0.20}, {0.50, 0.25}};
    constexpr std::size_t n = 4;
    const auto tree = build_optimal_draft_tree(p, n, 3, 2);
    std::array<std::size_t, n> parent, depth, rank;
    std::array<std::size_t, 3> fanout;
    std::array<std::uint64_t, n * mask_words_per_row(n)> mask;
    if (!flatten_draft_tree(tree, {parent, depth, rank, mask, fanout})) {
        return 1;
    }
    std::cout << expected_accepted_tokens(tree, p) << '\n'; // 2.53
}
```

The implicit root contributes one guaranteed token and uses no draft slot or mask row. The builder fills up to `N` slots, including zero-probability paths, subject to the following limits.

- Supply at least `D` rows and `K` columns of finite probabilities in [0, 1]. Depth starts at 1, rank at 0. Every parent uses the same `p[depth - 1][rank]` for a given child depth and rank. Rows can be unsorted and are never normalized.
- An optional fifth argument like `std::array<std::size_t, 3>{2, 2, 1}` caps total nodes per depth. A zero cap blocks all further growth.

Flattening accepts shuffled nodes and emits stable breadth-first order. Use disjoint buffers. For `m = tree.size()`, supply three arrays of length `m` and a fan-out array covering the deepest level. `no_parent` denotes the implicit root. `fanout[d]` counts edges from depth `d` to `d + 1`.

With `s = mask_words_per_row(m)`, supply `m * s` words. Bit `j % 64` of word `i * s + j / 64` is set exactly when `j` equals `i` or is its ancestor. Padding is zero. For topological parents, call `build_causal_mask(parents, mask)` directly. Both runtime functions allocate nothing and return `false` before writing on invalid links or short buffers.

## Optimality

The scorer computes `1 + sum(path products)` with `long double` intermediates. No child outweighs its parent, so the heaviest frontier node is a globally best remaining choice. Greedy heap construction costs O(NK log(1 + NK)) time and O(NK) space after validation.

With caps, keep the heaviest paths that fit each level. Their sorted masses dominate those of any feasible tree by induction, since every parent shares the same next row. Selecting the globally heaviest retained paths, breaking ties shallow-first and then in level order, preserves ancestry. Hence an optimum exists among level prefixes.

The dynamic program scores each node budget and minimum last-level width. Each prefix requires a known number of parents from the previous level. A descending scan over widths computes all minima in one pass. With M retained candidates, the DP uses O(NM) time and reconstruction space.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_tree_builder

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DSPEC_MEDUSA_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The combined sanitizer option requires GCC or Clang. With a Visual Studio generator the Release benchmark is in `build-release/Release`. CTest checks exhaustive optimality through N = 10, all 135 cap combinations for a depth-3 binary tree, chain and uniform baselines, monotonicity, malformed inputs and mask invariants through 129 nodes.

## Example measurements

GCC 13.3 on Linux x86-64, `-O3`, D = 16, K = 4. Rows start at high (0.80, 0.09, 0.04, 0.02), medium (0.55, 0.18, 0.08, 0.04) or low (0.32, 0.15, 0.08, 0.05) and decay by 0.97 per level.

Token counts include the guaranteed token. Timings below use the medium profile and report median latency across seven warmed batches. The DP cap is 12 nodes per level. Flattening includes the greedy tree's mask. The benchmark prints both scores and timings for every profile.

| N | High tokens | Medium tokens | Low tokens | Greedy µs | Capped DP µs | Flatten µs | Mask only µs |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 4.2913 | 2.8665 | 1.9669 | 1.09 | 19.0 | 0.097 | 0.030 |
| 32 | 4.7602 | 3.1817 | 2.0800 | 2.13 | 40.7 | 0.138 | 0.049 |
| 64 | 5.2049 | 3.4570 | 2.1661 | 4.44 | 80.5 | 0.252 | 0.090 |
| 128 | 5.5621 | 3.6918 | 2.2275 | 12.13 | 192.5 | 0.702 | 0.379 |
