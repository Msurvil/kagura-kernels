# spec-draft-early-stop-gate

A standalone MIT C++20 controller for speculative decoding. It decides when to send a
draft prefix for verification. Each stream owns an `EarlyStopGate` with inline storage
for up to 256 proposals and no runtime dependencies beyond the standard library.

## Use

Link the CMake target `spec_draft::spec_draft` after `add_subdirectory`, or compile
both files in `src/` with `include/` on the include path.

```cpp
#include <spec_draft/early_stop_gate.hpp>
#include <array>

int main() {
    spec_draft::GateConfig config;
    config.policy = spec_draft::Policy::ewma;
    config.k_min = 2;
    config.k_max = 6;
    spec_draft::EarlyStopGate gate(config);

    const auto first = gate.step(std::array{0.95, 0.03, 0.02});
    if (!first || first->stop()) return 1;
    const auto next = gate.step(std::array{0.34, 0.33, 0.33});
    if (!next || !next->stop() || next->length != 2) return 1;

    // The target accepted the first token and rejected the second.
    return gate.verify(1) ? 0 : 1;
}
```

Call `step` **after** each draft token. A stop includes that token. Send the prefix
to the target, then call `verify(accepted_prefix)` to learn and begin the next round.
Only the accepted tokens and the first rejection have observed labels. A premature
or oversized verification returns false. Invalid steps and steps after a stop
return `std::nullopt`. These errors preserve state. Use `discard()` to abandon a
round while retaining calibration.

## Decisions

- `estimate` accepts an unsorted span of float or double probabilities. Values must
  be finite in [0, 1], with positive total mass at most 1 + 1e-6. The earliest
  maximum wins ties. The margin is the largest probability minus the runner-up
  (zero runner-up for a singleton). Truncated entropy is `-sum(p * ln(p))` in nats
  over positive supplied entries, with no renormalization or inferred tail.
- `GateConfig::valid()` checks bounds including `1 <= k_min <= k_max <= 256`
  (defaults 1 and 6). Invalid construction throws `std::invalid_argument`. Valid
  construction, drafting, feedback and reporting use no heap allocations.
- At the maximum the gate always stops. Below the minimum it always continues.
  In between it checks entropy, increase from the preceding step, margin, then
  the chosen policy. Defaults allow any entropy, a rise up to 0.75 nats, and
  any margin. Set either entropy limit to positive infinity to disable it.
  Equality with a threshold continues drafting.

| Policy | Stop condition |
| --- | --- |
| `confidence` | Raw `p_max < confidence_threshold` (default 0.65). |
| `expected_gain` | Survival `S_t = product(p_max[1..t]) < cost_ratio` (default 0.4). With each maximum a proxy for conditional acceptance, `sum(S_j)` is expected accepted length and `S_t` is its marginal gain. |
| `ewma` (default) | Scaled confidence below `clamp(base + gain * (target - rate), 0, 1)`. The base is `confidence_threshold`. The acceptance rate starts at the target (0.8) and moves toward each observed label with weight 0.05. Default gain is 0.5. |

`calibration()` reports lifetime raw and scaled ECE in ten equal-width bins, with
1 in the last bin. ECE is the sum of absolute per-bin residual sums divided by
the number of observed labels. Each prediction is recorded before feedback.
For binary acceptance, scaled confidence is `q = sigmoid(logit(p_max) / T)`.
Verification updates `1/T` by subtracting `temperature_rate * sum((q-y)*logit(p_max)) / k_max`
and clamps it to [0.25, 4]. The fixed divisor gives each observed label equal
weight regardless of prefix length. Exact certainty stays fixed. The rate defaults to 0.02,
and zero freezes scaling at T = 1. All policies report calibration. Only EWMA
uses it for decisions.

## Build and verify

Use CMake 3.16+ with a C++20 compiler. The commands below use the repository's
build wrapper. Outside this environment omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/early_stop_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSPEC_DRAFT_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration builds on Windows, use `--config Release` for the build
and `-C Release` for CTest. The combined sanitizers require GCC or Clang with a
Unix driver. The eight tests include randomized numerical parity, allocation
counting and deterministic work comparisons across three seeds.

## Release benchmark

`bench/early_stop_bench.cpp` replays synthetic top-8 predictions and verification
outcomes indexed by output position. Prose and code alternate easy and hard runs,
with longer easy runs for code. Random entropy uses only uncertain tokens.
Each round emits the accepted prefix plus one correction or bonus token.

The timed CPU workload includes the gate and feedback. A 40×40 matrix-vector
product represents each draft token, with eight products per verification call
plus one per proposed token. The traces are generated outside the timer.
These timings depend on the hardware and cost assumptions. Real inference gains
depend on draft and target latency and the actual distribution of acceptance.

Measured on Linux x86-64, GCC 13.3, Release, seed 20261229. Each cell gives
**output tok/s / µs per round** from the median of three runs of 32,768 output
tokens after warmup. Adaptive policies used `k_min = 1`, `k_max = 5` and otherwise
default settings.

| Strategy | Prose | Code | Random entropy |
| --- | ---: | ---: | ---: |
| fixed-2 | 380,611 / 5.419 | 491,727 / 5.295 | 254,792 / 5.336 |
| fixed-3 | 379,756 / 6.170 | 524,358 / 6.170 | 222,300 / 6.221 |
| fixed-4 | 360,789 / 7.040 | 537,054 / 7.047 | 197,324 / 7.042 |
| fixed-5 | 341,034 / 7.913 | 538,093 / 7.915 | 175,759 / 7.914 |
| confidence | 382,286 / 6.716 | 599,100 / 6.868 | 285,266 / 4.484 |
| gain | 390,323 / 6.612 | 597,056 / 6.918 | 279,424 / 4.623 |
| ewma | 411,163 / 6.244 | 598,765 / 6.872 | 282,842 / 4.522 |

| EWMA result | Prose | Code | Random entropy |
| --- | ---: | ---: | ---: |
| Mean draft length | 2.385 | 3.500 | 1.000 |
| Throughput gain over fastest fixed K | +8.0% | +11.3% | +11.0% |
| Raw → scaled ECE | 0.0265 → 0.0216 | 0.0056 → 0.0023 | 0.0037 → 0.0031 |

Confidence and EWMA incurred the same number of projections on these traces.
Their timing differences include run-to-run noise. The random-entropy gain
comes from allowing K = 1, below the shortest fixed baseline.
