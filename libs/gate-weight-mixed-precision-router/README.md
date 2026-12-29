# gate-weight-mixed-precision-router

An MIT-licensed C++20 library for choosing MoE expert precision and replaying routing traces. The router emits decisions for a caller to execute. The simulator models traffic and latency without loading expert tensors. No external libraries are required.

## Build and measure

Use CMake 3.20+ with GCC, Clang or MSVC 19.44. For a Visual Studio generator, add `--config Release` to the build, `-C Release` to CTest, and run the executable from `build-release/Release/`.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_mixed_router --save-trace demo.gwmr --sweep sweep.csv > frontier.csv
./build-release/bench_mixed_router --trace demo.gwmr > replay.csv

# GCC or Clang
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DMIXED_ROUTER_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

The benchmark reports median ns/layer on stderr over nine batches of 32,768 calls after warmup. It cycles through 128 prebuilt inputs at K=8, M=1 and M=4. The sub-microsecond target depends on shape and hardware. The replay uses a separate 40-layer trace by default. Stdout contains the entire Pareto CSV.

## Route one layer

Link the CMake target `mixed_router::mixed_router`. Use separate output and scratch spans of at least M×K elements each, disjoint from all inputs. Each bitmap uses bit `id % 64` of word `id / 64`. An empty bitmap means no residents.

```cpp
#include <mixed_router/router.hpp>

int main() {
    using namespace mixed_router;
    const std::uint32_t ids[]{0, 1, 2, 3};
    const float weights[]{0.1f, 0.6f, 0.25f, 0.05f};
    const float sensitivity[]{1.0f};
    const std::uint64_t vram[]{0b0001}, ram_hi[]{0b0110}, ram_lo[]{0b1111};
    const Residency maps{4, vram, ram_hi, ram_lo, {}};
    const Policy policy{0.2f, 1, 1, 0.5f};
    Decision output[4];
    std::uint32_t scratch[4];
    auto result = route_layer_precision(0, {4, ids, weights}, sensitivity,
                                        maps, policy, output, scratch);
    return result.status == RouteStatus::ok ? 0 : 1;
}
```

- Inputs are flat token-major arrays with K > 0 and at most UINT32_MAX slots. Weights, sensitivities, thresholds and boosts must be finite and nonnegative.
- A slot requests high precision if `w * (1 + sensitivity_boost * s) >= tau_gate` or it ranks in that token's `top_n_force_hi`. Rows may be unsorted. Upgrade and downgrade flags compare the actual precision with this request.
- VRAM_HI (MXFP4) always wins for free. RAM_HI (IQ2_XXS) costs one fetch per activation, including repeated IDs. Reserve mandatory RAM_HI-only copies first. Allocate the remaining layer cap to high requests in descending `w * s` order, then larger weight and earlier flat index. The common layer sensitivity makes weight ordering sufficient.
- Prefer RAM_LO to NVME_LO for IQ1_S fallback. Check status before using output. Missing copies or impossible mandatory fetches produce errors.
- Bitmap access is O(1). Bounded radix selection on fixed-width keys keeps total work O(M×K) with no heap allocation. Lowering the threshold adds eligible requests. Adding VRAM frees fetches. Neither change reduces high-precision gate mass at a fixed cap.

## Offline simulation

`<mixed_router/simulator.hpp>` exposes `replay`, `sweep`, `pareto_frontier` and `write_csv`. Synthetic traces use seeded Zipf sampling without replacement, temporal top-k reuse and normalized Pareto gate weights. The default grid crosses VRAM budgets of 1, 2 and 4 GiB with RAM high budgets of 2, 4 and 8 GiB and five gate thresholds.

Placement uses the replay trace itself. Rank layer/expert pairs by total sensitivity-weighted gate mass, filling VRAM first and RAM high next. Independently place the most frequent low copies in RAM and the rest on NVMe. Budgets round down to whole experts. `ReplayModel` configures sizes, rates, fixed layer cost, low RAM capacity and routing policy.

| CSV metric | Definition |
| --- | --- |
| `hi_mass_coverage` | Sum of high weights divided by total weight |
| `kld_reduction` | Sum of high `w * s` divided by total `w * s` |
| `ddr5_bytes_per_round` | Mean RAM_HI plus RAM_LO bytes |
| `nvme_bytes_per_round` | Mean NVME_LO bytes with direct transfers |
| `ms_per_round` | Fixed layer costs plus serialized transfer times at configured GiB/s |

KLD reduction estimates the fraction of all-low error avoided, assuming either high format removes the slot's modeled loss. It requires no logits. Both ratios return zero for a zero denominator. Exact pairwise dominance maximizes the two quality metrics and minimizes the other three, requiring at least one strict improvement. Tied configurations retain input order.

### Binary trace v1

All fields are little-endian. The file begins with ASCII `GWMR` followed by six uint32 values in order (version 1, rounds, layers, tokens, K, experts per layer). Next come one IEEE binary32 sensitivity per layer and packed (uint32 expert ID, binary32 gate weight) pairs in round, layer, token, slot order. Dimensions must be positive with K ≤ experts. `load_binary_trace` checks sizes before allocation and rejects malformed values. Offline errors throw standard exceptions.
