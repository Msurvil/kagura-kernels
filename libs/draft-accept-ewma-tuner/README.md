# draft-accept-ewma-tuner

A dependency-free C++20 library for choosing speculative verification widths from 1 to 16. Each tuner holds its own fixed-size state. Use one per independent stream or batch. Distributed under the [MIT license](LICENSE).

## Integration

Use `add_subdirectory(draft-accept-ewma-tuner)` and link `draft_accept::tuner`. The library also builds directly from the two files in `src/` with `include/` on the include path.

```cpp
#include <draft_accept/tuner.hpp>
#include <cstdio>

int main() {
    draft_accept::TunerConfig config;
    config.initial_width = 3;
    draft_accept::AdaptiveWidthTuner tuner(config);

    // Two drafts took 0.40 ms in total. Verification took 1.05 ms.
    // The first draft was accepted and the second rejected.
    if (!tuner.observe_prefix({tuner.width(), 0.40, 1.05}, 1)) {
        return 1;
    }
    std::printf("Next width is %zu\n", tuner.width());
}
```

Report one completed round per update. Width `M` includes a guaranteed output token and `M - 1` proposals. Bypass (`M = 1`) has zero draft time. Use the actual executed width even when it differs from the recommendation.

- `observe_prefix(timing, accepted)` updates the successful positions and the first rejection, if any. Later positions retain their estimates.
- `observe(timing, rates)` accepts up to 15 conditional probabilities starting at position one. Each rate is conditional on reaching that position. An empty span updates only timings. Independent batch rates can cover positions beyond the executed width.
- **Leaving bypass requires evidence.** A bypass round yields no acceptance samples. Supply independent rates or report occasional speculative probe rounds to detect recovery. The tuner never forces a probe.

Invalid configurations throw `std::invalid_argument`. Invalid updates return `false` without changing any state. Use finite probabilities in [0, 1], nonnegative draft times, positive verification times and `0 < tau_fast < tau_slow`. Timing inputs must leave room for finite costs and scores. All arrays use zero-based indexes, so `tuner.tracker().predict()[M - 1]` gives the prediction for width `M`.

## Decision rule

For every observed series, the EWMA gain is `1 - exp(-1 / tau)` per sample. Defaults are 1.5 and 12 observations. Both tracks start at the configured priors (0.5 acceptance, 0.2 ms per draft, 1 ms verification per width). Seed `config.tracker.verify_ms` with measured costs when available. Only the executed width's verification estimate changes. Draft time is normalized by proposals made. Timing predictions average the fast and slow estimates.

For each position, let `g = slow - fast`. The conditional estimate `a = fast + 0.5 g / (1 + (g / 0.025)²)` gives the slow estimate more weight when the two tracks agree. One pass evaluates all widths.

```text
E[accepted(M)] = sum over k = 1..M-1 of (a[1] × ... × a[k])
T_round(M)     = verify_ms[M-1] + (M-1) × draft_ms_per_token
score(M)       = (1 + E[accepted(M)]) / T_round(M)
```

The same best width must strictly improve throughput by at least `delta_pct` (default 1%) for `dwell_rounds` consecutive valid rounds (default 5). A lost margin or a different winner resets the streak. Ties retain the current width when optimal, otherwise the narrowest maximizer wins. Bypass competes under the same rule, so negligible losses near break-even stay inside the hysteresis margin.

## Build and verify

The repository uses `oss-build-slot` to schedule local builds. Outside this workspace, omit that prefix. CMake 3.20+ and a C++20 compiler suffice.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDRAFT_ACCEPT_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
./build-rel/ewma_tuner_bench
```

For multi-configuration builds on Windows, pass `--config Release` to the build and `-C Release` to CTest. The combined ASan and UBSan option uses GCC or Clang on Linux.

Nine tests cover EWMA accuracy, all 136 legal prefix outcomes, independent scoring parity, hysteresis, regimes, noise, invalid inputs, bitwise replay and allocation counting. With full conditional rates, all 18 tested regime changes settled at the exact optimum in 5–10 rounds with one switch each. The stationary noise tests saw zero switches in 70,000 rounds. The allocation test saw zero C++ heap allocations over 100,000 updates and predictions. Convergence depends on available samples, costs and hysteresis settings.

## Benchmark

The seeded trace (13579) cycles through code, prose and random text at acceptance probabilities 0.85, 0.55 and 0.15 for 256 rounds each, repeated 128 times. All policies share realized prefixes and timing jitter (±2%). The tuner receives independent per-position rates with ±0.03 noise, including during bypass. The simulated device uses 0.08 ms per draft and tiered verification costs from 1.00 to 1.90 ms. The tuner starts with these timing priors.

On Linux x86-64 (Ryzen 7 5800X, GCC 13.3 Release), the median of nine passes over 98,304 precomputed observations was **265.14 ns/round**. The adaptive policy switched 384 times. The table reports simulated end-to-end throughput, using realized tokens divided by total draft and verification time, plus measured controller time for the adaptive policy. Trace generation and telemetry collection are excluded.

| Policy | Tokens | tok/s | Adaptive gain over fixed |
| --- | ---: | ---: | ---: |
| Adaptive | 248,688 | 1,759.19 | — |
| Fixed M = 1 | 98,304 | 999.96 | 75.93% |
| Fixed M = 3 | 183,772 | 1,395.04 | 26.10% |
| Fixed M = 5 | 229,548 | 1,441.36 | 22.05% |
| Fixed M = 8 | 269,896 | 1,386.58 | 26.87% |
