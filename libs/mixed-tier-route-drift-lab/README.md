# mixed-tier-route-drift-lab

A standalone, MIT-licensed C++20 library for comparing baseline and quantized MoE routes across up to 40 layers. It accepts dense logits or ranked expert IDs with gate masses. The only build dependency beyond the C++ toolchain is CMake 3.20 or newer.

## Build and run

The repository uses `oss-build-slot` to schedule local builds. Omit that prefix outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/route_drift_bench
./build-rel/route_drift_bench --scalar --csv > layers.csv

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DROUTE_DRIFT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Link the `route_drift` target. Linux builds support GCC and Clang, including combined ASan and UBSan. For MSVC 19.44 with a multi-configuration generator, add `--config Release` to the build and `-C Release` to CTest. AVX2 is isolated in one translation unit and selected at runtime on supported x86 hosts. Use `-DROUTE_DRIFT_ENABLE_AVX2=OFF` for a scalar-only binary.

## Analyze a run

```cpp
#include <route_drift/report.hpp>
#include <route_drift/synthetic.hpp>
#include <iostream>
#include <vector>

int main() {
    using namespace route_drift;
    constexpr std::size_t tokens = 64, experts = 128, k = 6;
    std::vector<float> x(tokens * experts), y(tokens * experts);
    std::vector<Route> base(tokens), quantized(tokens);
    std::vector<Metrics> scores(tokens);
    DriftTracker tracker(tokens);
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
        generate_layer(42, layer, experts, {.noise_sigma = 0.05f}, x, y);
        select_routes(x, experts, k, base);
        select_routes(y, experts, k, quantized);
        tracker.push_layer(base, quantized, scores);
    }
    write_markdown(std::cout, tracker.layers());
}
```

Replace `generate_layer` with paired row-major logit buffers for real data. Keep token order and K fixed across layers. For preselected routes, construct each `Route(ids, masses, margin)` in rank order with unique 32-bit IDs, finite nonnegative masses with positive total, and a finite nonnegative margin. The constructor normalizes masses. Logit selection uses a stable softmax over the selected experts and breaks ties by lower ID. K ranges from 1 to 32. Each finite logit row needs at least K+1 scores to measure the boundary margin.

`compare` scores a single pair. `push_layer` returns layer means and optionally writes every token's metrics. `histories()` exposes each token's accumulated divergence, flip count and last flip. Reuse storage with `reset()`. Selection, `batch_margins`, `batch_jaccard`, comparison and tracking allocate no heap memory on valid calls once buffers and tracker exist. Reports may allocate. Invalid arguments throw `std::invalid_argument`. A 41st layer throws `std::out_of_range`. A rejected layer leaves tracker state unchanged.

## Reading the results

Layer metrics are arithmetic means of token scores. A flip means the selected **set** changed. A pure reordering can change top-1 and RBO without counting as a flip.

| Field | Definition |
| --- | --- |
| Jaccard, Recall@K, top-1 | For intersection size I, these are I/(2K−I), I/K and the indicator that the first IDs match. |
| Weighted Jaccard | Sum of pairwise minima divided by sum of pairwise maxima. Gate vectors align by expert ID, with zero mass for missing experts. |
| Gate L1, cosine distance | Sum of absolute gate differences and 1 minus cosine similarity on the same aligned vectors. |
| RBO | Let A(d) be the shared fraction of the first d ranks. Extrapolated RBO is (1−p) Σ from d=1 to K of p^(d−1) A(d), plus p^K A(K). Default p is 0.9. Endpoints 0 and 1 give top-1 and recall. |
| Divergence, cumulative divergence | D(l) = 1 − mean Jaccard at layer l. The cumulative value sums D from layer 0 through l. |
| Delta, spike, amplification | Delta is the change in D since the previous layer. A positive rise of at least 0.05 flags a spike by default. Amplification is D(l)/D(0). |
| Ever flipped, cascade gap | Fraction of tokens that have flipped at least once, and P(flip now given a previous flip) minus P(flip now given a previously stable set). These conditional rates use adjacent layers and describe association. |
| Margin, margin_flip_r | Baseline sorted logit[K−1] − logit[K] with zero-based indexing, and its Pearson correlation with the binary flip indicator. |

Set `TrackerOptions` to change persistence, spike threshold or backend. Both `LayerSummary::margins` and `tracker.margins()` expose flip counts and probabilities in bins starting at 0, 0.01, 0.05, 0.1, 0.25 and 0.5, inclusive. Undefined values from zero initial divergence, constant variables or empty groups appear as empty CSV fields and `n/a` in Markdown.

## Reproducible benchmark

The benchmark uses 40 layers × 4,096 tokens × 128 experts, Top-6 and seed 20261229. Each layer starts with standard normal logits. At depth l it applies scale 0.995 − 0.0025l, Gaussian noise with standard deviation 0.02 + 0.0015l, and a +3.5 outlier on channel 7 at layers 12 and 28. It rounds to a 1/16 grid and adds 1.5 to channel 31 for tokens that flipped in the previous layer. This deliberately injects a downstream effect.

One token at one layer counts as one comparison, giving 163,840 comparisons per pass. Timings are single-threaded medians of five passes after one warm-up, excluding data generation and reporting. The full pass selects both routes. Analysis time sums the per-layer tracking calls on those routes. The default output includes margin bins and a Markdown layer table. With `--csv`, the layer table goes to stdout and diagnostics go to stderr.

### Measured Release results

Linux x86-64, Ryzen 7 5800X, GCC 13.3.0. Timing varies with host load.

| Backend | Timed work | ms/pass | ms/layer | Mtokens/s |
| --- | --- | ---: | ---: | ---: |
| AVX2 | Selection + analysis | 162.102 | 4.053 | 1.011 |
| Scalar | Selection + analysis | 167.843 | 4.196 | 0.976 |
| AVX2 | Analysis only | 13.825 | 0.346 | 11.851 |
| Scalar | Analysis only | 13.796 | 0.345 | 11.876 |

The two 40-row CSV reports matched byte for byte. Mean Jaccard was 0.847290, Recall@6 was 0.908828 and RBO was 0.889273. The tracker flagged both injected outliers at layers 12 and 28. Cumulative divergence reached 6.108417 and layer 39 divergence was 3.112 times layer 0 divergence.

Across all pairs, 49.77% flipped. The margin/flip correlation was −0.301284. Flip probability fell from 72.34% below a 0.01 margin to 17.02% at margins of at least 0.5. The mean cascade gap across 39 transitions was 23.93 percentage points.
