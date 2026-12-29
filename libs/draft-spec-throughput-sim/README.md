# draft-spec-throughput-sim

A standalone C++20 library for choosing draft depth **K**, peak branch width **M** and draft GPU cache slots **S** under a hard VRAM ceiling. It uses the standard library and runs on the CPU. The [MIT license](LICENSE) applies.

## Build and run

Use CMake 3.20+ with GCC, Clang or MSVC 19.44. The commands use the workspace's `oss-build-slot` scheduler. Outside this workspace, omit that prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/spec_sim_bench
./build-rel/draft-spec-throughput-sim --csv > pareto.csv
./build-rel/draft-spec-throughput-sim --markdown --frontier > pareto.md
```

The [full CSV](examples/pareto.csv) shows the best tree at each feasible S for three [example profiles](examples/profiles.hpp). At S = 0, target-only decoding also competes. The [Markdown frontier](examples/pareto.md) keeps only rows that strictly improve throughput over all lower slot counts in that regime. Both formats support `--frontier`.

## Supply your own profiles

Link the CMake target `spec_sim`. Keep the latency arrays alive and unchanged while using the model. Memory sizes are bytes and latency samples are microseconds.

```cpp
#include <spec_sim/optimizer.hpp>
#include <spec_sim/simulate.hpp>

int main() {
    using namespace spec_sim;
    constexpr std::uint64_t MiB = 1024 * 1024;
    const Memory memory{24576 * MiB, 18432 * MiB, 512 * MiB, 128 * MiB, 256 * MiB, 12};
    const VerifyLatency verify[]{{1100, 9}, {1100, 9}, {1100, 9}, {1200, 11}, {1410, 15}};
    const DraftLatency draft[]{{254, 36}, {172, 24}, {134, 19}};
    const Model model({memory, verify, draft}, {0.81, 0.66, 0.75, 0.54, 0.42, 0.50, 0.33, 0.28});
    const auto grid = enumerate_trees({8, 3, 8, 5});
    const auto plan = optimize(model, grid).best;
    const auto mc = simulate(model, plan.tree, plan.allocation.draft_slots, 100'000, 2026);
    return mc.tokens_per_second > 0 ? 0 : 1;
}
```

The grid limits are depth, children per parent, peak width and total positions. You can also pass a span of explicit trees. Grid construction and report formatting may allocate. Model construction, evaluation, optimization and simulation use no heap allocations on valid inputs.

## How a cycle works

* Each fanout `b[i]` applies to every parent at level i. For example, `Tree{2,1,3}` drafts 2, 2 and 6 nodes. K = 3, M = 6 and the target checks P = 11 positions including the root. All levels are drafted before verification.
* Given a surviving prefix, each sibling independently succeeds with probability `alpha[i]`. The accepted path follows the first successful sibling. One extra token comes from the target, either a correction or a bonus. For arbitrary conditional probabilities at up to eight levels, `q[i] = 1 - (1 - alpha[i])^b[i]` and `E[tokens] = 1 + q[1] + q[1]q[2] + ... + q[1]...q[K]`.
* Reserve fixed memory including KV and peak workspace. Target-only decoding fills the remaining bytes with whole target slots up to the configured maximum. Speculation first reserves the draft base and S draft slots, then fills the remaining target slots the same way. Falling below the target minimum makes S infeasible. The difference from the target-only count is `delta_target(S)`.
* `draft[S]` gives the cost per depth step and per additional node. Draft time is `K * step_us + (P - 1 - K) * extra_node_us`. Use `verify[P - 1]` for a flattened batch or select `VerifyAxis::width` for `verify[M - 1]`. Verification time is `base_us + delta_target(S) * per_lost_target_slot_us`. Sample any plateau or knee directly. Unmeasured sizes are excluded.
* Net rate is `1e6 * E[tokens] / (draft_us + verify_us)`. The target-only baseline has K = S = 0, M = P = 1 and costs `verify[0].base_us`. The model assumes serial stages and fixed latencies per configuration. Correlated siblings and execution overlap would require different assumptions.

Coordinate ascent alternates the best tree at fixed S with the best S for that tree. The grid pass guarantees a global optimum over the supplied candidates. It skips a tree only if combining the cheapest step and extra-node costs with zero eviction still loses. Equal rates favor fewer draft slots, then fewer positions, then lexicographic fanouts.

## Reproducible benchmark

On a Ryzen 7 5800X host with GCC 13.3 Release, the median of five 1,536-scenario sweeps was **59.301 ms** (**38.607 µs/scenario**, **25,902 scenarios/s**). Each sweep varies eight knees, four slopes, four eviction costs, four draft scales and three acceptance curves. It includes profile creation and solving, with the 388-tree grid built once. Mean modeled speedup was **2.520×**.

The following rates use the synthetic 24 GiB profile with a ten-position plateau and a target-only rate of 909.091 tok/s. Only solver runtime was measured on the host. The Monte Carlo column uses 100,000 tokens per row and seed 2026.

| Regime | K* | M* | S* | Target slots | Analytical tok/s | Monte Carlo tok/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low | 2 | 6 | 7 | 30 | 1506.203 | 1505.818 | 1.657× |
| Mixed | 4 | 4 | 9 | 26 | 2189.806 | 2189.814 | 2.409× |
| High | 7 | 2 | 11 | 22 | 3361.546 | 3351.658 | 3.698× |

## Verification

The simulator advances through draft levels and verification, samples sibling outcomes individually and charges the full final cycle even when the token limit cuts it short. The 27 seeded 100,000-token parity cases each require less than 1% relative error. The largest observed was 0.4803%. The nine tests also cover exhaustive search, a local optimum, allocation counting, boundary conditions and report output.

```sh
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSPEC_SIM_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```
