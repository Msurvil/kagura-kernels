# mixed-tier-mxfp4-top-pick

A standalone C++20 library for choosing which sparse MoE experts to upgrade to
MXFP4 under a byte budget. Supply measured improvements and incremental storage
costs. The result is a sparse tier manifest. The library uses only the standard
library and is distributed under the [MIT license](LICENSE).

## Example

Link the CMake target `mxfp4::mxfp4` and include the public headers.

```cpp
#include <mxfp4/manifest.hpp>
#include <mxfp4/selector.hpp>

int main() {
    using namespace mxfp4;
    constexpr auto mib = gib / 1024;
    const Candidate experts[]{
        // layer, expert_id, p, delta_kld, delta_bytes
        {4, 0, .50, .024, 6 * mib},
        {4, 1, .25, .036, 5 * mib},
        {4, 2, .25, .036, 5 * mib}
    };
    const LayerLimit bounds[]{{4, 1, 2}};
    UpgradeSelector selector(experts, bounds);
    selector.prepare_exact(10 * mib);
    auto plan = selector.select(Strategy::exact, 10 * mib);
    auto json = export_manifest(plan.promoted, Format::json);
    auto ids = import_manifest(json, Format::json);
    auto rows = selector.compare(10 * mib);
    auto drift = selector.analyze(Strategy::exact, 10 * mib, {.trials = 32, .seed = 7});
    return ids.size() == 2 && rows.back().bytes == plan.bytes && drift.worst_regret >= 0 ? 0 : 1;
}
```

The gradient ranks expert 0 first, gaining 0.012 and leaving 4 MiB unused.
The exact solution picks experts 1 and 2 for a gain of 0.018.

## Selection rules

Each candidate has a unique unsigned 32-bit `(layer, expert_id)` pair, routing
probability in [0, 1], finite nonnegative distortion improvement conditional on
routing, and positive 64-bit byte cost. Use consistent KL or L2 units throughout.
The additive gain is `sum(p * delta_kld)`. Interactions between promotions are
outside this model. Each strategy respects the budget and per-layer count bounds.

| Strategy | Decision rule |
| --- | --- |
| `routing` | Descending routing probability |
| `kld` | Descending unweighted distortion improvement |
| `gradient` | Descending `p * delta_kld / delta_bytes` |
| `exact` | Maximize total gain using 0/1 knapsack DP |

The first three break ties by ascending key. They reserve the cheapest completion
of every layer floor, then take each ranked item if a feasible completion remains.
Equal costs and unrestricted layers give ordinary Top-K. Exact selection uses
double-precision gains, prefers lower spend on equal gain, and resolves remaining
ties by deterministic traversal in key order. `compare` reports all four results
in table order. Gain per GiB uses actual bytes spent and is zero for an empty plan.

The selector copies inputs and reuses scratch storage. Copy or export the
borrowed `promoted` span before the next call. Use a separate selector per thread.
Ranked solves allocate nothing after construction. `prepare_exact(max_budget)`
makes successful selection, comparison and analysis allocation-free through that
budget. Otherwise the DP workspace grows on demand.

DP uses exact integer costs divided by their GCD or a sorted grid of reachable
sums. For N candidates and C columns, unconstrained DP takes O(NC) time with
one score row and NC decision bits. A binding cap adds count states through the
cap. A floor alone saturates the count at the floor. Counts collapse after each
layer. Irregular costs can yield exponentially many sums. Exceeding the DP
table limit (third constructor argument, 256 MiB by default) raises
`std::length_error`. Invalid measurements, duplicate keys, invalid bounds and
infeasible budgets raise `std::invalid_argument`.

## Drift and manifests

`analyze` freezes the original plan, then reruns the strategy under seeded
independent uniform relative perturbations of routing and distortion (default
±10%). Routing is clipped to [0, 1] without layer renormalization. Optional
`variance` adds uniform noise of half-width `sqrt(3 * variance)`, clipped to the
optional confidence interval. With only an interval, noise interpolates from the
estimate toward either bound. `uncertainty_scale` scales this sampling before
relative drift. Set both radii and the scale to zero for a fixed calibration.

Mean and minimum Jaccard compare frozen and refitted keys. Two empty sets score
one. Worst regret is the largest perturbed exact gain minus the frozen plan's
gain on that same sample. It includes any original optimization gap and requires
the exact workspace even for ranked strategies.

JSON uses an array of objects such as `[{"layer":4,"expert_id":1,"tier":"MXFP4"}]`.
CSV uses the header `layer,expert_id,tier` and unquoted rows. Only promoted keys
appear. All others stay compact. Import accepts this schema, rejects duplicate
keys and malformed records, and sorts keys. Output is canonical with LF for CSV.

## Build and verify

CMake 3.20+ and a C++20 toolchain are required. The commands use the shared
workspace's `oss-build-slot` wrapper. Omit that prefix on standalone systems.
Use GCC or Clang for the sanitizer configuration.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/selector_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DMXFP4_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

## Measured benchmark

`selector_bench` prints CSV for every integer budget from 1 through 16 GiB.
Synthetic calibration uses 40 layers of 128 experts, skewed routing, layer-dependent
distortion, 3% estimate standard deviation, 8/12/16 MiB upgrades and no count
limits. Model seed 20261229 and drift seed 9187 are fixed. Latency is the median
of seven warm solves, excluding setup and eight drift trials per strategy.
Selected results from Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release follow.

| GiB | Strategy | ms | KL reduction | KL/GiB | Mean Jaccard |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | routing | 0.294 | 0.032996 | 0.032996 | 0.7867 |
| 1 | kld | 0.288 | 0.016931 | 0.016931 | 0.6138 |
| 1 | gradient | 0.289 | 0.060341 | 0.060578 | 0.8514 |
| 1 | exact | 1.035 | 0.060496 | 0.060496 | 0.8493 |
| 8 | routing | 0.244 | 0.151347 | 0.018918 | 0.9363 |
| 8 | kld | 0.258 | 0.120355 | 0.015044 | 0.8740 |
| 8 | gradient | 0.256 | 0.195887 | 0.024486 | 0.9144 |
| 8 | exact | 7.241 | 0.195887 | 0.024486 | 0.9137 |
| 16 | routing | 0.250 | 0.213677 | 0.013355 | 0.9438 |
| 16 | kld | 0.274 | 0.205069 | 0.012820 | 0.9250 |
| 16 | gradient | 0.271 | 0.258437 | 0.016152 | 0.9303 |
| 16 | exact | 14.738 | 0.258437 | 0.016152 | 0.9299 |
