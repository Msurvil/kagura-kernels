# mixed-tier-layer-kld-ablation

`mixed-tier-layer-kld-ablation` is a standalone C++20 library for analyzing per-layer quantization choices in deep mixture-of-experts models. It has no runtime dependencies and uses the repository's MIT license.

## Capabilities

- Stores measured KLD, JS divergence, top-1 flip rate, and byte footprint for every precision option of every layer.
- Validates contiguous layer records and finite non-negative measurements.
- Evaluates complete assignments or single-layer and subset ablations against a chosen baseline option.
- Combines additive sensitivity with pairwise interaction deltas and reports aggregate layer order, Spearman stability, and Kendall stability across calibration prompts.
- Extracts an exact non-dominated frontier with dynamic programming over byte buckets. A quantum of one byte gives exact byte totals. Larger quanta provide controlled discretization for large model tables.
- Compares downgrade choices with a greedy KLD-per-GiB-saved heuristic.
- Exports deterministic CSV and JSON reports.
- Computes seeded percentile bootstrap confidence intervals for mean measurements.

The public header is `include/mixed_tier/ablation.hpp`, and all functions are in the `mixed_tier_layer_kld` namespace. A table can use any number of named precision levels. The `Precision` enum supplies the conventional `High`, `Mid`, `Low`, and `Ultra` labels for callers that want standard names.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
./build-rel/ablation_bench
```

For sanitizer verification:

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Small usage sketch

```cpp
#include "mixed_tier/ablation.hpp"

using namespace mixed_tier_layer_kld;

AblationTable table({
    LayerRecord{0, {
        {"High", Measurement{0.01, 0.002, 0.01, 8192}},
        {"Mid",  Measurement{0.03, 0.006, 0.03, 4096}},
        {"Low",  Measurement{0.08, 0.015, 0.08, 2048}},
    }},
});

const auto frontier = exact_pareto_frontier(table);
write_csv_report(table, "layer_ablation.csv");
write_json_report(table, "layer_ablation.json");
```

`exact_pareto_frontier` returns points sorted by total bytes. Each point contains the selected option index for every layer. `greedy_marginal_kl_per_gib` starts from the largest-footprint option in each layer and repeatedly chooses the lowest KLD increase per GiB saved until the requested target is reached or no downgrade remains.

## Reproducible benchmark result

The Release benchmark uses 40 layers, four precision options, a fixed seed, and a 1 KiB byte quantum. On the build host one final run measured **0.830 ms** for frontier solving. Timing varies with host scheduling. Its top ten sensitive layers were `38,37,3,1,39,36,2,0,14,33`. The full Pareto curve printed by the run is:

```text
81920:1.351;83968:1.332;86016:1.314;88064:1.297;90112:1.279;92160:1.262;94208:1.245;96256:1.228;98304:1.212;100352:1.195;102400:1.178;104448:1.162;106496:1.145;108544:1.128;110592:1.111;112640:1.095;114688:1.078;116736:1.062;118784:1.045;120832:1.028;122880:1.012;124928:0.996;126976:0.981;129024:0.965;131072:0.949;133120:0.940;135168:0.930;137216:0.921;139264:0.911;141312:0.902;143360:0.893;145408:0.884;147456:0.875;149504:0.867;151552:0.858;153600:0.849;155648:0.840;157696:0.832;159744:0.823;161792:0.815;163840:0.806;165888:0.798;167936:0.789;169984:0.781;172032:0.772;174080:0.764;176128:0.755;178176:0.747;180224:0.738;182272:0.730;184320:0.722;186368:0.714;188416:0.706;190464:0.697;192512:0.689;194560:0.681;196608:0.673;198656:0.665;200704:0.657;202752:0.648;204800:0.640;206848:0.632;208896:0.624;210944:0.616;212992:0.608;215040:0.599;217088:0.591;219136:0.583;221184:0.575;223232:0.567;225280:0.559;227328:0.551;229376:0.543;231424:0.535;233472:0.526;235520:0.518;237568:0.510;239616:0.502;241664:0.494;243712:0.486;245760:0.478;247808:0.470;249856:0.462;251904:0.454;253952:0.446;256000:0.438;258048:0.430;260096:0.422;262144:0.414;264192:0.406;266240:0.398;268288:0.390;270336:0.382;272384:0.375;274432:0.367;276480:0.359;278528:0.351;280576:0.343;282624:0.335;284672:0.327;286720:0.320;288768:0.312;290816:0.304;292864:0.297;294912:0.289;296960:0.282;299008:0.274;301056:0.267;303104:0.259;305152:0.252;307200:0.245;309248:0.237;311296:0.230;313344:0.223;315392:0.216;317440:0.209;319488:0.202;321536:0.195;323584:0.188;325632:0.182;327680:0.175
```
