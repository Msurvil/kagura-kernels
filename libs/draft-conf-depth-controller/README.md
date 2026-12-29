# draft-conf-depth-controller

A standalone C++20 library for choosing how many speculative tokens to draft before verification. It handles depths 1–8 and uses only the standard library. Each controller holds its own calibration history. Drafting, feedback and reset use fixed storage and allocate no heap memory.

## Use

Link the CMake target `conf_depth::conf_depth` after adding this directory with `add_subdirectory`. Pass a nonempty, descending span of `float` or `double` probabilities to `step` after each draft. This example drafts two proposals and receives one acceptance followed by a rejection.

```cpp
#include <conf_depth/controller.hpp>
#include <array>

int main() {
    conf_depth::Controller controller;
    const std::array top{0.50, 0.25, 0.125};
    const auto first = controller.step(top);
    if (!first || first->stop()) return 1;

    const auto second = controller.step(top);
    if (!second || !second->stop()) return 1;

    controller.observe(first->features.confidence, true);
    controller.observe(second->features.confidence, false);
    controller.reset();  // Start the next block with the updated calibration.
}
```

Use the raw top probability for each verified proposal, through the first rejection inclusive. Omit any unverified suffix. The caller owns synchronization if sharing a controller.

## Decision rule

- `features` contains confidence `p1`, margin `p1 - p2` (missing `p2` is zero) and truncated entropy `-sum(p log p)` in nats. Zero entries contribute zero. Omitted mass is neither included nor redistributed.
- `alpha` estimates acceptance conditional on all earlier proposals passing. Calibration starts at the identity. Each observation decays all bin counts by `decay` (default 0.995) and adds a trial to the nearest of 21 evenly spaced knots. Each knot retains one prior trial at its original probability. Weighted isotonic regression pools adjacent violations and linear interpolation gives the prediction.
- Let `S(t) = product(alpha[1..t])`. Expected committed tokens are `E(t) = 1 + sum(S(1)..S(t))`. The verifier supplies one correction on rejection or one bonus token on full acceptance. Utility is `U(t) = E(t) / (t * draft_ms + verify_ms[t-1])` in tokens/ms.
- The next proposal adds an expected `S(t) * alpha_next` tokens. By default the current alpha forecasts the next one. Pass `step(top, next_confidence)` to calibrate an available next-step forecast instead. Once `k_min` is reached, stop at the first `S(t) < tau_stop` or `U(t+1) < U(t)`. Ties continue. At `k_max` the decision always stops and `next_utility` is empty. This is a one-step optimum. Unseen confidence changes and irregular verification costs can move the global optimum.

`Config` clamps `k_max` to [1, 8], then `k_min` to [1, k_max]. Defaults span all eight depths with `tau_stop = 0.10`. Both `decay` and `tau_stop` must be in [0, 1]. Supply measured per-proposal draft time and total verification time for each depth in milliseconds. Costs must be finite and nonnegative with positive block times and representable utilities. Invalid costs, decay or thresholds cause construction to throw `std::invalid_argument`.

Probabilities must be finite, within [0, 1] and have positive total mass at most one, allowing rounding error. Invalid inputs and calls after stopping return `std::nullopt` without advancing the block. Invalid feedback returns `false` without updating calibration.

## Build and test

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/conf_depth_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCONF_DEPTH_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

`oss-build-slot` schedules builds in this workspace. Omit that prefix elsewhere. Combined sanitizers require a GCC or Clang Unix driver. Disable tests and the benchmark with `-DBUILD_TESTING=OFF -DCONF_DEPTH_BUILD_BENCH=OFF` for a library-only build.

## Benchmark

Two Linux x86-64 Release runs each used 20,000 synthetic blocks per domain in the order code, math, prose (seed 20260417). Median decision latency across seven passes was **61.23 ns/step** and **66.54 ns/step**, respectively, for four probabilities. Timing includes block resets and excludes trace generation and calibration updates.

On the same 199,411 reached labels, expected calibration error fell from **4.99%** for raw confidence to **1.04%** for online predictions recorded before each block's feedback. ECE uses ten equal-width bins per domain and weights errors by sample count.

| Policy | Modeled tok/s | Adaptive speedup |
| --- | ---: | ---: |
| Adaptive (mean K 4.00) | 2,454.03 | 1.0000× |
| Fixed K=2 | 1,706.41 | 1.4381× |
| Fixed K=4 | 1,882.82 | 1.3034× |
| Fixed K=6 | 1,918.44 | 1.2792× |
| Fixed K=8 | 1,898.91 | 1.2923× |

All policies replay the same potential outcomes. Throughput divides realized committed tokens by total modeled draft and verification time, charging even rejected suffixes. Defaults use 0.10 ms per draft and `1.00 + 0.04 * (K - 1)` ms per verification. Decision latency is measured separately. Actual inference speedups depend on the workload and device.

## License

MIT. See [LICENSE](LICENSE).
