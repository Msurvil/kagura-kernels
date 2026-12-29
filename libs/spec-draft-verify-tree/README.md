# spec-draft-verify-tree

MIT-licensed C++20 library for speculative decoding. The library uses only the standard library, borrows all buffers, and performs no heap allocation or recursion. Link the CMake target `spec_draft_verify_tree::spec_draft_verify_tree` after `add_subdirectory(spec-draft-verify-tree)`.

## Example

```cpp
#include <spec_draft_verify_tree/spec_draft_verify_tree.hpp>
#include <array>

int main() {
    using namespace spec_verify;
    constexpr std::size_t n = 4, vocab = 3;
    const std::array<NodeId, n> parents{-1, 0, 0, 2};
    const std::array<TokenId, n> tokens{-1, 1, 2, 0};
    std::array<NodeId, n * DraftTree::storage_per_node> storage{};
    std::array<std::uint64_t, n * ((n + 63) / 64)> mask{};
    DraftTree tree;
    if (tree.build(parents, tokens, storage) != Status::ok ||
        tree.build_mask(mask) != Status::ok) return 1;

    const std::array<float, n * vocab> logits{0, 0, 1,  1, 0, 0,  1, 0, 0,  0, 1, 0};
    std::array<NodeId, n - 1> nodes{};
    std::array<TokenId, n> emitted{};
    auto result = verify_greedy(tree, vocab, logits, {nodes, emitted});
    // Accepted nodes [2, 3] emit [2, 0], then the bonus is 1.
    return result.status == Status::ok && result.accepted == 2 && result.bonus == 1 ? 0 : 1;
}
```

## Buffer and path contracts

- `N` includes one context root with parent `no_node` and an ignored token. IDs are array indices in any order. Keep all backing buffers alive and writable spans disjoint from other buffers. Only token values may change between calls without rebuilding.
- Building takes O(N) time and five `NodeId` slots per node. `verify_indices()` gives breadth-first order. Root depth is zero and `position_offset()[i]` is the optional position base plus depth.
- Masks take `N * tree.words_per_row()` 64-bit words and proportional time. Bit `j % 64` in word `j / 64` of row `i` marks a strict ancestor `j`. Pass `true` to include self. Padding is zero.
- Target row `i` predicts the next token after node `i`. Matrices are dense, row-major `N × vocab` in original ID order. Both verifiers check shapes and token IDs, then inspect only visited rows. On success, read `accepted` node IDs and `accepted + 1` tokens. The final token equals `bonus`.
- Greedy verification scans each reachable row once. The lowest token ID wins a logit tie. Duplicate matching children are explored to find the longest path, with lexicographic node ID order breaking ties. NaNs and all-negative-infinity rows are invalid.

## Stochastic verification

Call `verify_stochastic(tree, vocab, p, q, rng, scratch, {nodes, emitted})` with a `Philox` instance and `vocab` doubles of scratch space. Supply temperature-adjusted, nonnegative double weights with finite row sums and positive target mass. Use separate Philox streams for drafting and verification.

**Proposal row i describes how child i was drawn**, conditional on earlier proposals in ascending sibling ID order. The root proposal row is unused. For sampling without replacement, supply the updated law at each sibling. For deterministic top-k children, pass `{}` as `q` to use point masses. An all-zero proposal row or zero probability for the supplied token ends the sibling search and draws from the current residual.

For normalized current law `r` (initially `p`), accept a proposal `x ~ q` with probability `min(1, r[x]/q[x])`. Acceptance contributes mass `min(r[t], q[t])` to each token `t`. The rejection probability equals the sum of `max(0, r-q)`. On rejection, normalize that vector and try the next sibling, or sample the bonus from it. The two contributions sum to `r[t]` for every token. Induction over siblings gives the target law. The first acceptance moves to a fresh target row and a leaf supplies the bonus. This identity assumes correct proposal laws and exact arithmetic. The implementation uses double precision and 53-bit uniform draws from Philox4x32-10.

## Build and check

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG"
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
build-release/test_spec_verify distribution
build-release/bench_spec_verify

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DSPEC_VERIFY_SANITIZERS=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

These commands use GCC or Clang. With an MSVC multi-configuration generator, omit the GCC flags, build with `--config Release -j2`, and run CTest with `-C Release -j2`. Combined ASan/UBSan requires GCC or Clang.

The seeded distribution test uses 100,000 draws per case against `p = [0.04, 0.14, 0.32, 0.05, 0.45]`. Pearson χ² was 1.804 for a biased draft, 3.005 for conditional siblings, and 0.872 for fixed children (limit 18.467, four degrees of freedom). It also checks acceptance frequency and the next token after accepting the first child.

## Measured latency

AMD Ryzen 7 5800X, Linux x86-64, GCC 13.3, `-O3`, vocabulary 32,768. Median µs per round over seven warmed batches. Columns time separate operations, excluding tree setup and model inference. K excludes the root. Dense point-mass rows force full chain acceptance and one rejection at each binary fork. K = 64 spans two mask words per row.

| Shape | K | Accepted | Mask | Greedy | Stochastic |
|---|---:|---:|---:|---:|---:|
| Chain | 4 | 4 | 0.010 | 81.315 | 216.935 |
| Chain | 8 | 8 | 0.018 | 153.337 | 413.749 |
| Chain | 16 | 16 | 0.031 | 280.202 | 793.013 |
| Chain | 64 | 64 | 0.430 | 1043.274 | 3201.942 |
| Binary | 4 | 2 | 0.010 | 48.998 | 181.207 |
| Binary | 8 | 3 | 0.017 | 63.789 | 287.068 |
| Binary | 16 | 4 | 0.030 | 79.457 | 393.895 |
| Binary | 64 | 6 | 0.194 | 111.461 | 616.006 |
