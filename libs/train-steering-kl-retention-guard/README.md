# train-steering-kl-retention-guard

A standalone C++20 guard for linear steering edits. It evaluates labeled probes across domains and selects the largest scale that keeps every domain within its KL and Top-1 bounds while reaching a pooled target gain. It has no external library dependencies. See [LICENSE](LICENSE) for the MIT terms.

## Use

Supply the baseline logits and the logit change from one unit of steering. For a linear output head, the latter is the head applied to the steering direction without its bias. Each domain stores two flat row-major float arrays and one `{truth, target}` token pair per row. The truth token measures perplexity and the target token measures the desired change.

```cpp
#include <retention_guard/audit.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace retention_guard;
    ProbeSuite suite({
        {"code", 2, {1, 0}, {0, 1}, {{0, 1}}},
        {"math", 2, {2, 0}, {0, 1}, {{0, 1}}},
        {"reasoning", 2, {3, 0}, {0, 1}, {{0, 1}}}
    });
    const Bounds bounds{0.04, 0.90, 0.20};
    const auto sweep = suite.sweep(std::array{0.0, 0.5, 1.0, 1.5});
    const auto result = SafeScaleFinder(bounds).find(suite, {1.5, 1e-6});
    std::cout << audit_json(sweep, bounds) << '\n' << audit_json(result) << '\n';
    std::cerr << audit_markdown(result);
    return result.accepted() ? 0 : 1;
}
```

Use `result.applied_alpha` as the scale in your model. The guard returns zero on infeasibility or iteration exhaustion. It never mutates model weights. The example accepts about 0.61204. A rollback report includes the best sampled candidate for diagnosis.

## Metrics and decisions

For logits `b`, direction `d` and nonnegative scale `a`, the distributions are `P = softmax(b)` and `Q = softmax(b + a*d)`. Logarithms use nats. The guard averages rows within each domain.

| Metric | Domain statistic | Worst across domains |
|---|---|---|
| KL | Mean KL(P ‖ Q) | Maximum |
| JSD | Mean of (KL(P ‖ M) + KL(Q ‖ M)) / 2 with M = (P + Q) / 2 | Maximum |
| Top-1 preservation | Fraction with the same highest-ranked token | Minimum |
| Top-5 overlap | Mean intersection size divided by min(5, vocabulary) | Minimum |
| Perplexity ratio | exp(mean(log P(truth) − log Q(truth))) | Maximum |
| Target shift | Mean of log Q(target) − log P(target) | Minimum |

Lower token indices win ties. Flip rates are one minus preservation or overlap. Each worst value can come from a different domain. The target gate uses the mean across **all samples**, so larger domains carry more weight. Acceptance requires `worst.kl <= kl_cap`, `worst.top1_preserve >= top1_floor` and `target_shift >= min_target_shift`, with no slack. Reports show signed margins. Negative values give the exact violations, and a perplexity ratio exceeding double range appears as JSON `null` and Markdown `overflow`.

For affine logits, the derivative of KL is `a * Var_Q(d)`. A baseline winner that loses cannot return as the scale increases. This makes retention monotone. Target gain is concave and can peak inside the interval. When a retained candidate misses the target, the finder uses its slope, the mean of `d[target] - E_Q[d]`, to choose the next half. It checks the upper endpoint, bisects, and verifies the final candidate with scalar FP64. The absolute tolerance bounds the remaining scale interval after a feasible point is found. An unresolved search rolls back after the iteration budget (default 80). These guarantees assume the supplied affine logit model holds across the sweep.

## Build and verify

Use CMake 3.21 or later. A parent project can call `add_subdirectory` and link `retention_guard::retention_guard`. The workspace uses `oss-build-slot` to schedule builds. Outside this workspace, omit that prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/retention_guard_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DRETENTION_SANITIZE=ON -DRETENTION_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

With a multi-configuration generator, add `--config Release` to the build and `-C Release` to CTest. The combined sanitizer option requires GCC or Clang.

`ProbeSuite` owns the arrays and caches baseline probabilities in FP64, using about 16 bytes per vocabulary entry plus row metadata. Move large domain vectors into the constructor. `score_batch` and `evaluate_into` accept caller-owned spans and allocate nothing on valid calls. The owning sweep and report APIs allocate their outputs. On x86-64 the automatic backend checks for AVX2 and FMA at runtime. Use `Backend::scalar` for reference scores or configure `-DRETENTION_ENABLE_AVX2=OFF` to omit the vector kernel.

## Measured benchmark

One single-threaded Linux Release run on a Ryzen 7 5800X with GCC 13.3 and AVX2/FMA. The deterministic fixture uses seed 1729, 512 samples each for code, math and reasoning, and 32,768 tokens per row. The 16 candidates span 0 to 1.5 in steps of 0.1.

| Measurement | Result |
|---|---:|
| Fixture and baseline preparation | 1.007 s |
| Full sweep / mean per candidate | 5.125 s / 320.32 ms |
| Sample evaluations including scale zero | 4,795/s |
| Nonzero scales only, over full sweep time | 4,495 samples/s, 147.31 million entries/s |
| Scalar check at scale 0.5 | 1.153 s |
| Largest absolute domain KL or JSD difference at 0.5 | 6.94 × 10⁻¹⁸ |
| Scalar search and verification | 11.399 s, 14 bisections |

With KL cap 0.04, Top-1 floor 0.90, minimum gain 0.20 and tolerance 0.0001, the finder accepted **0.3465271** with upper bound 0.3466187. Maximum KL was 0.0281104, minimum Top-1 preservation was 0.900390625 and pooled gain was 0.3145168. Scale zero reuses the baseline and contributes no vocabulary entries to the throughput count.
