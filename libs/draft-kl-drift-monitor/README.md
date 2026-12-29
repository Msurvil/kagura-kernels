# draft-kl-drift-monitor

A standalone C++20 library for tracking disagreement between a target and a
speculative draft model. It reports KL, Jensen–Shannon divergence (JSD) and
Top-1 agreement per round. The guard can pause drafting, run shadow probes
and resume automatically. MIT licensed, with no external dependencies.

## Integration

Use CMake 3.21+ and link `draft_kl::draft_kl` after adding this directory with
`add_subdirectory`. Keep one `DriftGuard` per decoding stream. The caller
controls model execution and honors the guard's decision for the next round.

```cpp
#include <draft_kl/guard.hpp>

// paired(true) runs speculative decoding. paired(false) runs a shadow
// draft but uses only target output. Both return target and draft spans.
template<class Paired, class TargetOnly>
void decode_round(draft_kl::DriftGuard& guard, Paired paired, TargetOnly target_only) {
    if (guard.drafting_enabled() || guard.probe_due()) {
        const auto [target, draft] = paired(guard.drafting_enabled());
        guard.update(draft_kl::measure_dense(target, draft));
    } else {
        target_only();
        guard.skip_round();
    }
}
```

For telemetry alone, call `DriftMonitor::update(metrics)`. Measurement,
updates, resets and queries allocate no heap memory. A monitor stores up
to 1,024 samples inline. Window updates normally take constant time and
can rescan the bounded buffer when removing an outlier loses precision.

## Probability contract

- `measure_dense(target, draft)` takes equal, nonempty spans of either
  `float` or `double` in the same vocabulary order.
- `measure_top_k(target, draft)` takes 16–64 unique `TokenProbability{id,
  probability}` entries per list, in any order. It joins the union by ID,
  assigning zero to absent tokens. The lowest ID wins ties.
- Values must be finite and in [0, 1]. Each total must be within 1e-6 of
  one. The library divides by the measured totals to correct rounding.
  For truncated lists, pass `TopKMass::Conditional` as the third argument
  to allow lower positive totals and condition each list on retained mass.

Metrics use natural logs and double precision. For target P, draft Q and
M = (P + Q) / 2, KL is Σ P log(P/Q) and JSD is (KL(P‖M) + KL(Q‖M)) / 2.
These are exact divergences for the supplied distributions. Omitted tails
cannot be inferred. A positive P with zero Q gives **infinite KL** and
triggers fallback. Use dense inputs or a shared support when independent
truncation would create artificial gaps. Malformed input sets `Metrics::error`
and fails `valid()`. Keep IEEE floating-point semantics enabled.

## Guard defaults

| State | Behavior |
| --- | --- |
| Healthy | Draft normally. Start the rolling mean with the first sample. |
| Warning | Keep drafting while rolling KL or CUSUM is at least half its limit. Clear when both fall below half. |
| FallbackDisabled | Run eight target-only rounds. Each `skip_round()` advances the cooldown. An `update()` here counts as a skip and ignores its input. |
| ProbeRecovery | Require three consecutive shadow probes with KL ≤ 0.1 nats. A failed probe restarts cooldown. |

Invalid input or KL ≥ 5 nats trips immediately, even on the first measurement.
Rolling mean KL ≥ 1 over the latest 32 samples or one-sided CUSUM ≥ 2 also
disables drafting. Each finite sample updates `S = max(0, S + KL - 0.2)`.
`last_trigger()` retains the most recent cause until another trip or `reset()`.

`guard.monitor()` exposes `lifetime()` and `window()` with Welford means,
sample standard deviations (zero below two samples) and Top-1 match rates.
KL and JSD EWMAs start at the first sample with subsequent weight 0.1.
Invalid and infinite-KL rounds have separate counters and stay out of
aggregates. Entering probing resets the window, EWMAs and CUSUM. Lifetime
statistics include finite probes and survive until `reset()`.

Tune `GuardConfig` against representative traffic. Invalid settings throw
`std::invalid_argument`. Use finite positive limits, positive probe counts,
window size 1–1,024 and EWMA weight in (0, 1]. Recovery KL must be nonnegative,
at most the finite CUSUM reference, below the spike threshold and below
half the rolling limit.

## Verification and latency

The commands use the workspace's build scheduler. Omit the `oss-build-slot`
prefix on standalone systems.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DDRAFT_KL_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/kl_drift_bench
```

All nine tests passed on Linux with GCC 13 Release and Clang 18 ASan+UBSan.
Two seeded stationary workloads produced zero warnings or fallbacks in
200,000 rounds. The stale-cache injection tripped in one round. These
results describe the synthetic workloads. Real traffic may need different
limits, and divergence alone cannot identify the underlying fault.

Measured on one Ryzen 7 5800X thread, Linux x86-64, GCC 13 Release. Each
row reports the median of five 100,000-round trials after 2,048 warmups.
Inputs rotate through 16 seeded pairs. All rows include guard updates.
Sparse rows include alignment of independently shuffled IDs.

| Input | ns/round | rounds/s |
| --- | ---: | ---: |
| Precomputed metrics | 28.79 | 34,739,339 |
| Sparse K=16 | 561.68 | 1,780,386 |
| Sparse K=32 | 1,260.36 | 793,426 |
| Sparse K=64 | 2,978.16 | 335,778 |
| Dense 64 | 1,385.35 | 721,837 |
| Dense 1,024 | 21,179.33 | 47,216 |
