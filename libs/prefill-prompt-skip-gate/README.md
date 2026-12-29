# prefill-prompt-skip-gate

A standalone MIT-licensed C++20 library for routing long prefill prompts through
Transformer or MoE layers. A gate produces a byte mask and increasing indices
for dense execution. Skipped rows pass through unchanged.

**Tail safety.** Every nonempty prompt retains its last query, including when
`tail_w = 0`. Dense tail execution alone cannot guarantee identical next-token
logits. Earlier skipped updates can change keys and values in later attention.
Set `require_exact_logits = true` from the first layer to keep the entire prompt
dense. For attention, keep full-context K/V and use original positions for
queries and causal masking. Packing a token-local MLP needs no change to attention.

## Use

Add the repository with `add_subdirectory` and link `prompt_skip::prompt_skip`.
This example keeps rows 0, 4, 5, 6 and 7 using just the token norm.

```cpp
#include <prompt_skip/gate.hpp>
#include <prompt_skip/rows.hpp>
#include <array>

int main() {
    std::array<float, 8> state{1, 2, 3, 4, 5, 6, 7, 8}, scratch{};
    prompt_skip::Config config{.num_layers = 4, .skip_start_layer = 2,
        .min_skip_len = 8, .sink_k = 1, .tail_w = 2, .keep_ratio = 0.4,
        .weights = {1, 0, 0}};
    prompt_skip::Gate gate(config, state.size());
    auto plan = gate.route(state.size(), 2, {.width = 1, .tokens = state});
    auto batch = std::span(scratch).first(plan.indices.size());
    prompt_skip::compact_rows<float>(plan.indices, 1, state, batch);
    for (auto& x : batch) x *= 2;
    prompt_skip::scatter_rows<float>(plan.indices, 1, batch, state);
    return state == std::array<float, 8>{2, 2, 3, 4, 10, 12, 14, 16} ? 0 : 1;
}
```

Construct one gate per concurrent caller with the maximum prompt length.
Its scratch space costs 17 bytes per token on 64-bit systems. Valid routing,
row copies and estimates allocate no heap memory. Decision views expire on
the next call or gate destruction. Use disjoint buffers, a positive row width
and exactly one packed row per index. Both copy functions check all indices
before writing and preserve the bit patterns of trivially copyable elements.

## Routing and salience

By default, layers 0–15 of 32 and prompts shorter than 1,024 run densely.
Starting at layer 16, the first 4 and last 128 rows are protected. Windows
clip to the prompt and may overlap. The gate retains the highest-scoring
`ceil(keep_ratio * middle)` unprotected rows, defaulting to 25%. Lower positions
win ties. Set `skip_start_layer = num_layers` to disable skipping.

Pass contiguous float matrices in `Features`. Token states and residual deltas
each have shape `[L, width]`. Routing probabilities have shape `[L, experts]`
with entries in [0, 1] and row sums within 1e-5 of one. Use signals already
available before the work being skipped, such as the previous layer's delta.

```text
score = token_norm * ||x||₂ + entropy * (-Σ p log p) + delta_norm * ||Δ||₂
```

Coefficients default to one and must be finite and nonnegative. A zero
coefficient disables its input. Zero probabilities contribute zero. The gate
reads only middle rows, and needs no features when keeping all or none of them.
Invalid inputs throw `std::invalid_argument`, and invalid layer or capacity
requests throw `std::out_of_range`.

`score_tokens` scores every row. `Backend::automatic` chooses AVX2 at runtime
when available. Both kernels use four double accumulators per norm, the same
reduction order and the same scalar natural logarithm. Tests compare score
bits and decisions with `Backend::scalar` in the same build.

## Quality and work estimates

`plan.diagnostics` reports the routing reason, clipped window sizes, middle
counts and fraction of middle salience retained. The fraction uses row counts
when all scores are zero and is one for an empty middle. It is a ranking
diagnostic. Measure accuracy on model outputs for the intended workload.

`prompt_skip/estimate.hpp` provides `estimate(plan.keep_mask, model)`. For each
of FLOPs and weight bytes, the cost is `fixed + per_row * retained_rows`.
FLOPs also include `flops_per_causal_pair * Σ(i + 1)` over retained queries
at their original indices. The dense baseline includes every row. Put shared
weight reads in `fixed` and only genuinely repeated reads in `per_row`.
Counts are exact for these assumptions, with checked 64-bit arithmetic.
Sum layers with `Estimate::operator+=` before computing reduction percentages.
A zero baseline reports zero savings.

## Build and verify

Requires CMake 3.21+ and a C++20 compiler. The local `oss-build-slot` wrapper
can be omitted outside this workspace. For a multi-configuration generator
select Release with `--config Release` and `ctest -C Release`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/prompt_skip_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPROMPT_SKIP_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The combined sanitizers require GCC or Clang. Use `-DPROMPT_SKIP_AVX2=OFF`
for a scalar-only build.

## Release benchmark

Measured on Linux x86-64 with a Ryzen 7 5800X, GCC 13.3 and AVX2. The
benchmark uses default routing on layer 24, 128-wide synthetic states and
deltas, 8 experts and seed 2026. After 5 warmups it times 31 batches of
`65536 / L` decisions. Latencies are per-call batch averages. Timing includes
scoring, selection and mask/index generation. Feature generation, row copies,
estimation and model execution are excluded. Lengths below 1,024 bypass scoring.

| L | Kept | Median µs | p95 µs | Mtok/s | Salience % | FLOPs saved % | Weight bytes saved % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 0.042 | 0.043 | 6029.07 | 100.00 | 0.00 | 0.00 |
| 512 | 512 | 0.074 | 0.150 | 6964.51 | 100.00 | 0.00 | 0.00 |
| 1024 | 355 | 76.796 | 78.466 | 13.33 | 25.87 | 57.47 | 65.31 |
| 2048 | 611 | 164.940 | 166.476 | 12.42 | 25.88 | 63.72 | 70.15 |
| 4096 | 1123 | 342.739 | 345.932 | 11.95 | 25.88 | 67.97 | 72.58 |
| 8192 | 2147 | 674.025 | 678.784 | 12.15 | 25.87 | 71.07 | 73.79 |
| 16384 | 4195 | 1501.196 | 1509.093 | 10.91 | 25.88 | 72.89 | 74.39 |
| 32768 | 8291 | 2999.342 | 3025.111 | 10.93 | 25.88 | 74.05 | 74.70 |
| 65536 | 16483 | 6232.574 | 6285.454 | 10.52 | 25.89 | 74.53 | 74.85 |

The estimates cover one layer with two FLOPs per multiply-add. All rows
produce keys and values. Only retained queries pay for query and output
projections and 512 FLOPs per causal pair. Attention weights are read once.
Each retained row reads one
expert's three 128 × 512 matrices without reuse, at two bytes per weight.
Sharing expert weights across rows reduces the potential weight savings.
These percentages exclude routing overhead and do not predict wall-clock speedup.
