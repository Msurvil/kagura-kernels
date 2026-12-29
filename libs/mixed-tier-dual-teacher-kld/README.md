# mixed-tier-dual-teacher-kld

A standalone MIT C++20 library for comparing a quantized candidate with two teachers over the full vocabulary. It accepts three aligned rows of FP32 logits and an observed next-token ID. All probability calculations and reductions use FP64.

## Use

Add the repository with `add_subdirectory` and link `mixed_kld::mixed_kld`. The library requires only the C++ standard library.

```cpp
#include <mixed_kld/gate.hpp>
#include <array>

int main() {
    using namespace mixed_kld;
    GateConfig config;
    config.retention_gap.mean = {0.005, 0.02};  // warn above, fail above
    DualTeacherGate gate(152 * 1024, 2, config);

    std::array<float, 4> fp{3, 2, 1, 0}, mid{3, 1.9f, 1, 0}, c{3, 1.8f, 1, 0};
    auto decision = gate.observe(0, fp, mid, c, 1);  // stage 0, target token 1
    auto stage = gate.stage_summary(0);
    auto pooled = gate.summary();
    return decision.verdict == Verdict::fail || stage->verdict == Verdict::fail
        || pooled->verdict == Verdict::fail;
}
```

`Evaluator::evaluate(fp, mid, candidate, target)` returns the same sample metrics without accumulating statistics. `log_softmax(input, output, backend)` writes to a caller-provided span of doubles. Use a separate evaluator or gate per concurrent stream.

## Interpretation

- Each teacher gets forward KL(T‖C), reverse KL(C‖T) and Jensen-Shannon divergence with equal mixture weights. All use natural logs and every vocabulary entry.
- `retention_gap = KL(FP‖C) - KL(FP‖Mid)`. A negative value means the candidate is closer to FP than Mid is in forward KL.
- Top-1 compares argmax IDs. Top-5 overlap is the fraction of shared IDs among the first `min(5, V)` choices. Lower IDs win ties. Flip rate is the fraction of Top-1 disagreements.
- For target loss `L = -log p[target]`, token perplexity delta is `exp(L_C) - exp(L_T)`. Corpus delta applies the same subtraction to exponentiated mean losses. It can differ from the mean token delta.

Each stage and the pooled stream track Welford mean and sample variance, maximum, and nearest-rank p95. Every sample has equal weight in the pooled stream. Only p95 is estimated once the seeded uniform reservoir fills (default 1,024 samples per stream). Empty summaries return `std::nullopt`. `reset()` restores the initial seeds.

Sample verdicts apply the maximum thresholds for both forward KLs and the signed gap. Summaries also apply their mean and p95 thresholds and both flip-rate thresholds. The highest severity wins. Thresholds are strict upper bounds, so equality stays in the lower band. Tune the illustrative defaults in `GateConfig` to your workload. Assign `{}` to a threshold or a set of limits to disable it.

Construction allocates three reusable double rows plus bounded statistics storage, O(V + (stages + 1) × reservoir size). Valid observations, summaries and reset allocate no heap memory. Empty, mismatched, oversized or non-finite rows, invalid IDs and target perplexities outside FP64 range throw before counts change.

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC 19.44. The commands use this workspace's `oss-build-slot` scheduling wrapper. Omit that prefix on systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/dual_teacher_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMIXED_KLD_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option is for Linux GCC/Clang. With a multi-configuration generator, use `--config Release` for the build and `-C Release` for CTest.

`Backend::automatic` selects AVX2/FMA when compiled and supported by the CPU and OS. Explicit `Backend::avx2` throws if unavailable. Set `-DMIXED_KLD_ENABLE_AVX2=OFF` for a scalar-only build. Both kernels subtract the row maximum before exponentiation. The SIMD kernel uses range-reduced exp and log polynomials and scalar tails. If any target loss exceeds 15 nats, reference normalization protects perplexity from amplified rounding error.

All seven tests passed in Linux Release, scalar-only Release and ASan+UBSan builds. The deterministic comparison against `Backend::scalar` measured maximum absolute error **5.59e-9** (limit 1e-6) across log-softmax outputs and sample metrics, including ties, logits in [-100, 100] and sizes through 155,648. Separate tests cover NaN/Inf rejection and count heap allocations.

## Measured throughput

Single thread, Linux, Ryzen 7 5800X, GCC 13.3 Release, V = 131,072. The benchmark cycles through four seeded input triplets, warms up each backend, alternates their order and reports median time over nine rounds of 24 full evaluations. Timing excludes data generation and workspace construction. Per-row throughput counts V positions per evaluation and total throughput counts 3V input logits.

| Backend | ms/sample | Mlogits/s per row | Mlogits/s total | Speedup |
|---|---:|---:|---:|---:|
| Scalar FP64 | 3.945 | 33.221 | 99.664 | 1.000× |
| AVX2/FMA | 1.215 | 107.845 | 323.535 | 3.246× |
