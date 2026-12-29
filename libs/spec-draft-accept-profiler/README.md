# spec-draft-accept-profiler

A standalone MIT C++20 library for measuring speculative decoding. It consumes completed verification rounds, so it needs no model runtime, device API, or external libraries. Link the CMake target `spec_draft::spec_draft`.

## Profile a stream

```cpp
#include <spec_draft/model.hpp>
#include <spec_draft/report.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace spec_draft;
    RoundProfiler p({1000, 64, 0.15}); // baseline us/token, window rounds, drift threshold
    Round r{4, 2, 200, 1200, 30, 70, "code"};
    if (p.ingest(r) != Status::ok) return 1;

    const auto fit = p.analyze();
    const Model model{fit.fitted_alpha, 0.05, 1.0}; // alpha, draft ms/token, baseline ms/token
    const auto best = model.optimal(std::array{1.02, 1.06, 1.12, 1.20});
    if (!best) return 1;
    std::cout << "K* = " << best->depth << '\n' << to_json(p);
    const auto bytes = serialize(p);
    RoundProfiler resumed({1});
    return restore(bytes, resumed) ? 0 : 1;
}
```

A round supplies draft length K, accepted prefix length A, then **draft, verify, I/O, rollback** in non-overlapping integer microseconds and an optional phase tag. Every round commits A + 1 tokens, including the target token on full acceptance. The example commits 3 tokens in 1,500 us, or 2,000 tok/s and 2× baseline speed.

- Use one profiler per ordered stream. Ingestion copies tags and updates fixed storage without heap allocations. It searches at most 32 phases and does constant work in K and window size. Analysis scans the depth buckets.
- Valid inputs have 0 ≤ A ≤ K ≤ 128. K = 0 commits one token and supplies no acceptance trial. Up to 32 distinct tags, including the empty tag, fit in a stream. Each holds up to 31 printable ASCII bytes.
- The constructor throws `std::invalid_argument` for a zero baseline, a window outside 1–1,024 rounds or a threshold outside (0, 1]. Ingestion returns a `Status` and leaves state unchanged on invalid input, excess phases or 64-bit counter overflow.

## Read the measurements

`totals()`, `by_depth()[K]`, `by_accepted()[A]` and `phases()` expose counts and all four latency components. The acceptance length histogram is the round count in each A bucket. Throughput is total committed tokens divided by total elapsed seconds. Speedup is baseline microseconds per token times committed tokens divided by elapsed microseconds. Ratios with a zero denominator return zero.

For position i starting at 1, `analyze().positions[i]` retains three exact counts.

| Count | Condition |
| --- | --- |
| offered | K ≥ i |
| reached | K ≥ i and A ≥ i − 1 |
| accepted | A ≥ i |

Conditional acceptance αᵢ is accepted / reached. Empirical survival is accepted / offered. The geometric fit uses one trial per accepted token plus one failure whenever A < K. Thus fitted α is total accepted / (total accepted + failed rounds). `accepted_fraction()` instead divides by all drafted tokens. Compare survival to αⁱ and observed mean commits to the fitted mean, weighted by the observed K distribution.

`drift()` compares fitted α in the latest W rounds with the preceding W rounds. Both windows must be full and contain trials. A signed difference reaching the threshold activates a rise or fall. Each entry into a direction increments its counter and records the one-based round number.

## Choose a depth

For constant conditional α and draft cost D per token, the expected commits and cost at depth K are

```text
E(K) = 1 + α + ... + α^K
C(K) = K D + V(K)
speedup(K) = baseline_ms × E(K) / C(K)
```

`Model::evaluate(K, verify_ms)` uses the finite sum, including at α = 0 and 1. Speculation wins strictly when C(K) / E(K) is below the M = 1 cost. Include any expected fixed I/O and rollback expense in V(K). `optimal()` scans the supplied costs for K = 1 through N in one pass. Ties favor the shorter depth, including K = 0 for baseline. Invalid inputs return an empty optional. Supply 1–128 positive, finite verification costs, a positive baseline, nonnegative draft cost and α in [0, 1].

## Reports and restart

`to_json(p)` and `to_csv(p)` produce locale-independent reports with the same metrics, in first-seen phase order and ascending bucket order. CSV uses `section,bucket,metric,value` rows. Export allocates its output. `serialize(p)` returns a versioned little-endian binary checkpoint with exact counters, configuration, drift history and a checksum. `restore(bytes, p)` validates before replacing the destination. Resume ingestion directly after a successful restore.

## Build and verify

Use CMake 3.20 or newer. The commands below use the workspace's build scheduler. Omit the `oss-build-slot` prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSPEC_DRAFT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/accept_prof_bench
```

For a multi-configuration generator, select Release with `--config Release` on the build and `-C Release` on CTest. The combined sanitizer option requires GCC or Clang. Set `BUILD_TESTING=OFF` and `SPEC_DRAFT_BENCHMARK=OFF` for a library-only build.

## Release benchmark

On Linux x86-64 with GCC 13.3 Release, median ingestion was **20.883 ns/round** (20.838–21.588 over nine timed passes). The profiler occupied 28,232 bytes. The benchmark precomputes 240,000 rounds with seed 73214, rotates four domains every 10,000 rounds and varies K from 4 to 12. One warm-up precedes timing. Generation and reporting are excluded.

The synthetic timings produced 919,741 committed tokens, 3.832 per round against a geometric fit of 4.013. At a 1 ms baseline the aggregate was 2,109.694 tok/s or 2.110×. The phase breakdown exposed a slowdown on code (0.808×) alongside gains on prose (2.565×), technical text (1.207×) and templates (3.879×). These rates describe the simulated workload. Only ingestion time measures host performance.

The benchmark also searches K = 1–32 with D = 0.065 ms and V(K) = 1 + 0.015 K + 0.002 K² ms, excluding I/O and rollback for this curve.

| Conditional α | 0 | 0.3 | 0.5 | 0.7 | 0.8 | 0.9 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Best K | 0 | 1 | 2 | 4 | 6 | 8 | 20 |
| Speedup | 1.000× | 1.201× | 1.498× | 2.051× | 2.546× | 3.465× | 6.176× |
