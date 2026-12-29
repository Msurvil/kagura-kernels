# eval-ppl-kld-gate-harness

A standalone C++20 library for gating quantized model changes on paired next-token logits. It needs only the standard library. Link the CMake target `ppl_gate` and include `<ppl_gate/report.hpp>` for the full API. Licensed under MIT.

## Run a gate

A suite is a rectangular grid of named prompts and stages. Supply one pair of equal-length float spans and a ground-truth token ID per cell. The spans share a vocabulary order and only need to remain valid during `observe`. The example uses an identity baseline and returns a nonzero exit code on failure.

```cpp
#include <ppl_gate/report.hpp>
#include <array>
#include <iostream>

int main() {
    namespace pg = ppl_gate;
    pg::Suite suite{{{"code", "loop"}, {"math", "sum"}}, {"early", "late"}};
    pg::GateConfig config;
    config.rules = {{pg::Metric::mean_kl, 0.04, 0.05},
                    {pg::Metric::ppl_delta_pct, 1.0, 1.5}};
    pg::QuantRegressionGate baseline(suite, config), trial(suite, config);

    for (std::size_t p = 0; p < suite.prompts.size(); ++p) {
        for (std::size_t s = 0; s < suite.stages.size(); ++s) {
            std::array<float, 3> ref{2, 0, -1}, quant{1.98f, 0.01f, -1};
            baseline.observe(p, s, ref, ref, 0);
            trial.observe(p, s, ref, quant, 0);
        }
    }
    pg::save_json(baseline.finish("baseline"), "baseline.json");
    const std::array reports{pg::load_json("baseline.json"), trial.finish("Q4")};
    std::cout << pg::comparison_markdown(reports);
    return reports.back().verdict == pg::Verdict::fail ? 1 : 0;
}
```

Use `ppl_gate::evaluate(ref, quant, target)` for a single sample. Both `evaluate` and successful `observe` calls allocate no heap memory. The gate reserves its slots during construction. Finalization, bootstrap and reporting can allocate. Duplicate or missing cells, mismatched shapes, invalid targets and nonfinite logits raise exceptions. PPL outside the FP64 range raises `std::overflow_error`.

## Metrics and decisions

- All logarithms are natural. Full-vocabulary NLL uses the maximum logit as an offset and a compensated FP64 sum. PPL is `exp(mean NLL)` over equally weighted cells. Delta PPL is candidate PPL minus reference PPL. The signed percentage change uses `100 * expm1(mean candidate NLL - mean reference NLL)`.
- Full KL measures `KL(reference || candidate)`. Top-64 KL renormalizes both distributions on the same 64 highest-ranked reference tokens and equals full KL for smaller vocabularies. JSD uses the full vocabulary and an equal-weight mixture.
- Ties favor lower token IDs. Top-1 flips when the winner changes. Top-5 flips when the set changes, including a single replacement. Overlap is the retained fraction of the top `min(5, V)` tokens. Rates and overlap range from zero to one.
- Each rule has a warning limit and a failure limit. Only strict exceedances trigger, with the worst rule determining PASS, WARN or FAIL. The example shows the defaults. Equal limits disable the warning band. Rules use overall point estimates. They can also check nearest-rank p95 KL, maximum KL, mean JSD and either flip rate. Set `config.kl_mode = pg::KlMode::top64` to gate restricted KL.
- Reports include overall, category and stage summaries. The default 2,000 bootstrap replicates use seed 42. Each replicate draws the original number of prompts with replacement within each category, keeping all stages together. Overall 95% intervals use nearest-rank percentiles for the selected mean KL, PPL percentage change, mean JSD and both flip rates. Categories containing one prompt contribute no resampling variation.
- `to_json` and `from_json` use the versioned `ppl_gate.v1` format with UTF-8 labels. Reports store the suite, target IDs, vocabulary sizes, statistics, thresholds and verdicts. Markdown puts each candidate in a column and compares PPL with the first report. Prompt and stage order, IDs and vocabulary sizes must match. Use the same reference model and tokenizer for all runs.

## Build and verify

Use CMake 3.20 or later with a C++20 toolchain. The commands below include the workspace build wrapper. Omit the wrapper when building outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPPL_GATE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
./build-rel/ppl_kld_gate_bench
```

For a multi-configuration generator, use `--config Release` when building and `-C Release` when testing. The combined sanitizer option targets GCC and Clang. The x86 fast path checks CPU and OS support at runtime. It uses AVX2 for ranking and AVX2/FMA for four-lane FP64 divergence calculations. Both paths share FP64 normalization to preserve PPL parity across stages of very different likelihoods. Force `Backend::scalar` for the reference or `Backend::avx2` to require SIMD. Configure with `-DPPL_GATE_ENABLE_AVX2=OFF` for a scalar-only build.

## Release benchmark

The benchmark uses 12 prompts across four categories, nine stages and 131,072 tokens per vocabulary. It generates paired logits once with seed 2026. Timings cover gate construction, 108 observations and finalization including the default bootstrap. Throughput counts 14,155,776 paired vocabulary positions per suite. Results are single-threaded medians of five runs per backend after one warmup each.

Measured on Linux x86-64 with a Ryzen 7 5800X and GCC 13 in Release mode.

| Backend | ms/suite | Mlogits/s |
| --- | ---: | ---: |
| Scalar FP64 | 436.367 | 32.440 |
| AVX2/FMA | 217.157 | 65.187 |

The measured speedup was 2.01x. Maximum absolute error against the scalar path was `4.73e-16` in the benchmark and `2.84e-14` in the deterministic parity test. The test limit is `1e-6`.
