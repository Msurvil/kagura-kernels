# prefill-chunk-budget-sizer

A dependency-free C++20 library for choosing the largest safe prefill chunk and
planning an entire prompt. Estimation, solving and planning use checked 64-bit
integer arithmetic and allocate no heap memory. No GPU runtime is required.

## Example

Link `prefill::chunk_budget_sizer` after adding this directory with
`add_subdirectory`. All sizes are in bytes except token counts.

```cpp
#include <prefill/chunk_budget_sizer.hpp>
#include <array>

int main() {
    constexpr std::uint64_t MiB = 1ULL << 20;
    const prefill::MemoryModel model{
        .fixed_bytes = 32 * MiB,
        .hidden_bytes_per_token = MiB / 8,
        .attention_bytes = MiB / 8,
        .kv_page_tokens = 16,
        .kv_page_bytes = MiB,
    };
    const prefill::Budget budget{
        .free_vram_bytes = 64 * MiB,
        .safety_margin_bytes = 8 * MiB,
        .scratch_limit_bytes = 16 * MiB,
        .kv_headroom_bytes = 8 * MiB,
    };
    const prefill::ChunkBudgetSizer sizer(model, {.min_chunk = 32, .max_chunk = 256, .tile_align = 32});
    const auto first = sizer.solve(budget, 0, 101);
    if (first.status != prefill::Status::ok) return 1;

    std::array<std::uint64_t, 4> chunks{};
    const auto plan = sizer.plan(budget, 0, 101, chunks);
    if (plan.status != prefill::Status::ok) return 2;
    // first.chunk_tokens is 64. The three chunks are 64, 32 and 5.
    return 0;
}
```

## Memory contract

For context `S`, chunk `C`, page size `P` in tokens and `A = attention_bytes`,
`estimate_peak(model, S, C)` computes

```text
activations = C * (hidden + qkv + mlp_act + moe_dispatch + logits_tail)
workspace   = C * A                    for flash_tiled
            = C * (S + C) * A          for materialized scores
scratch     = activations + workspace
kv_growth   = (ceil((S + C)/P) - ceil(S/P)) * kv_page_bytes
peak        = fixed_bytes + scratch + kv_growth
```

A chunk must satisfy **all three** limits. Equality is safe.

- `peak + safety_margin_bytes <= free_vram_bytes`
- `scratch <= scratch_limit_bytes`
- `kv_growth <= kv_headroom_bytes`

Use aggregate live bytes per token for the five activation terms and include all
heads in `A`. Include both keys and values across layers in each page. Supply
free VRAM **after** resident weights and existing context pages. Fixed bytes
cover additional peak overhead. Planning reuses scratch and deducts new KV
pages from both VRAM and KV headroom. The optional scratch and KV limits
default to unlimited.

The OOM guarantee applies to this model and budget snapshot. Reserve space for
fragmentation, padding and concurrent allocations. Refresh the budget and solve
again when external memory use changes.

## Solving and failure handling

- `solve(budget, S, remaining)` tests the largest allowed aligned length first,
  then binary-searches tile counts in **O(log C_max)**. Omitting `remaining`
  uses `max_chunk`. A final remainder below `min_chunk` is checked exactly,
  including an unaligned tail. An empty prompt needs no allocation.
- `plan` writes into a caller-owned span. Space for `ceil(prompt_len / min_chunk)`
  entries suffices. A successful plan sums exactly to the prompt length. If
  the minimum spans several tiles, the planner can shorten earlier chunks to
  make room for another minimum. On error, only the first `chunk_count` entries
  are valid and cover `planned_tokens`. A full span yields `output_too_small`
  if tokens remain.
- `insufficient_memory` reports the failed minimum or tail in
  `shortfall.required_tokens`. The `InsufficientMemory` fields `vram_bytes`,
  `scratch_bytes` and `kv_bytes` give exact, independent deficits. Convert each
  with `prefill::to_mib` for display. The limits overlap, so do not sum them.
- `invalid_config` covers unknown attention modes, zero page size or tile
  alignment, and a minimum that is zero, unaligned or above the maximum.
  An overflowing probe is infeasible. An unrepresentable minimum, shortfall
  or total context length yields `arithmetic_overflow`.

## Build and verify

Use CMake 3.21+ with a C++20 compiler. The commands below use this workspace's
`oss-build-slot` scheduling wrapper. Omit the wrapper outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/chunk_sizer_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DPREFILL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Eight tests cover arithmetic boundaries, exact deficits, allocation counts,
66,560 comparisons against exhaustive split feasibility and 25,000 seeded
sweeps. The sweeps independently checked 708,682 chunks and 17,184 complete
prompt sums, including both attention modes.

## Release benchmark

Measured on x86-64 Linux, 5800X, `g++` 13.3. Each value is the median of
seven batches. Solve times cover the first chunk at zero initial context
(32,768 calls per batch). Plan times include writing all chunk lengths.
The benchmark prints throughput and every schedule from 512 to 131,072 tokens.

The simulated 24 GiB device has 12 GiB free, a 512 MiB reserve, 512 MiB fixed
overhead and separate 8 GiB scratch and KV caps. Each 16-token page costs
1 MiB. Chunks use 32-token tiles and a 16,384-token maximum.

| Tokens | Flash solve ns | Flash plan ns | Chunks | Materialized solve ns | Materialized plan ns | Chunks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 16.4 | 20.2 | 1 | 16.4 | 20.1 | 1 |
| 8,192 | 16.3 | 20.2 | 1 | 16.0 | 20.5 | 1 |
| 16,384 | 137.1 | 154.0 | 2 | 112.7 | 265.8 | 3 |
| 32,768 | 135.4 | 284.4 | 3 | 113.7 | 770.2 | 7 |
| 65,536 | 135.5 | 548.8 | 5 | 112.6 | 2,644.9 | 22 |
| 131,072 | 136.3 | 1,475.8 | 12 | 112.5 | 14,113.4 | 117 |

Released under the [MIT license](LICENSE).
