# prefill-token-tile-binpacker

A dependency-free C++20 host library for scheduling mixture-of-experts prefill.
It turns routed token counts into a two-dimensional schedule of waves and lanes.
The caller owns the output storage and launches the kernels. MIT licensed.

## Use

Link the CMake target `prefill::tile_bin_packer`. The packer stores only its options
and can be shared by callers with separate output buffers.

```cpp
#include <prefill/tile_bin_packer.hpp>
#include <array>

int main() {
    std::array<std::uint32_t, 4> counts{0, 3, 32, 65};
    std::array<prefill::ExpertKind, 4> kinds{};
    std::array<prefill::Block, 8> blocks{};
    prefill::TileBinPacker packer({.lanes = 4, .gemv_cutoff = 4});
    const auto result = packer.pack(counts, blocks, kinds);
    if (result.status != prefill::Status::Ok) return 1;
    const auto first = result.placement(0);
    return first && first->wave == 0 && first->lane == 0 ? 0 : 1;
}
```

Supply disjoint spans, one kind per expert and up to `sum(ceil(count / 16))`
blocks. To size storage exactly, call `pack(counts, {}, {})` and use
`block_count` on `InsufficientStorage`. All errors leave both outputs unchanged.
The lane count must be positive. Counts and expert IDs are 32-bit unsigned,
with at most `UINT32_MAX` experts. Aggregate counts use 64 bits.

Each block holds `(expert_id, token_start, valid_tokens, padded_tokens)`.
Read only the valid rows starting at the expert-local offset. Zero-fill the
remaining rows up to `padded_tokens`, which includes the valid rows.

| Expert kind | Rule |
| --- | --- |
| Inactive | Zero tokens, no blocks |
| SmallGemv | Positive count at or below the cutoff, one unpadded block |
| TiledGemm | Above the cutoff, one GEMM block |
| SplitTile | Above the cutoff, two or more GEMM blocks |

## Scheduling and metrics

`Policy::Fixed16`, `Fixed32` and `Fixed64` round each GEMM expert to the selected
tile size. The default `Adaptive` policy rounds to 16 rows, the minimum possible
padding. It first covers each expert with the widest aligned tiles that fit.
Different widths may occur in one expert. Only its last tile can contain padding.

Each nonempty batch is one contiguous launch in 64, 32, 16, GEMV order.
Within a batch, local block `i` occupies lane `i % W` of wave
`first_wave + i / W`, where `W` is the lane count. The last wave may be partial.
GEMVs run longest first, breaking ties by expert ID.

The model charges each synchronous wave its largest padded row count. With
`P` padded GEMM rows, adaptive GEMM makespan reaches the lower bound
`16 * ceil(P / (16 * W))`. The packer keeps full waves and spends the available
idle capacity on partial 64 and 32 waves, in that order. If a partial wave
would exceed the bound, it splits each tile in that wave in half. The remaining
16-row tiles fill the remaining time. GEMV wave durations are added separately.
This model excludes launch latency and hardware-specific throughput differences.

- `padding_waste()` is `(padded_tokens - useful_tokens) / padded_tokens`.
  The common FLOPs per row cancel when expert matrix shapes are equal.
- `wave_count` sums `ceil(batch.block_count / W)` over batches.
  `thread_group_utilization()` is `block_count / (wave_count * W)`.
  Both ratios return zero for empty work.
- Packing uses constant scratch space and no heap allocations. With a cutoff
  up to 16, time is linear in experts plus blocks. Larger cutoffs add an
  in-place heap sort of the GEMV blocks.

## Build and verify

Use CMake 3.20 or newer. The commands below include the workspace's
`oss-build-slot` wrapper. Omit that prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/tile_packer_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPREFILL_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration generators, add `--config Release` to the build and
`-C Release` to the test command. The combined sanitizer option requires GCC
or Clang. Disable tests and the benchmark with `-DBUILD_TESTING=OFF` and
`-DPREFILL_BENCHMARK=OFF`.

The ten tests cover token-by-token uniform, Zipfian and extreme-skew coverage,
descriptor and schedule fixtures, exact metrics, bounds, allocation counting,
randomized parity and exhaustive tile choices for 8,000 three-expert cases.

## Release benchmark

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3. Each token selects six
distinct experts out of 128 using inverse-rank weights and seed `1729 + T`.
Both policies use 32 lanes and cutoff 4. Times are medians of nine samples
of 128 passes over the same 32 precomputed layers, alternating policy order.
They measure CPU packing only. The run checksum was `294198912`.

| T | Fixed64 µs/layer | Adaptive µs/layer | Adaptive M routes/s | FLOPs saved | Padding removed | Modeled makespan saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.494 | 0.573 | 669.8 | 60.46% | 83.73% | 67.64% |
| 128 | 0.608 | 0.745 | 1030.8 | 60.48% | 84.10% | 70.61% |
| 256 | 0.718 | 0.990 | 1551.8 | 59.42% | 83.61% | 62.30% |
| 512 | 0.813 | 1.228 | 2500.8 | 53.82% | 84.17% | 59.01% |
| 1024 | 0.833 | 1.331 | 4615.5 | 37.98% | 82.95% | 41.54% |
| 2048 | 0.891 | 1.352 | 9086.6 | 19.35% | 76.59% | 23.63% |
| 4096 | 0.998 | 1.447 | 16982.5 | 9.43% | 73.47% | 10.55% |

For aggregate padded rows `F` (Fixed64) and `A` (Adaptive) and useful rows
`U`, FLOPs saved is `(F - A) / F`. Padding removed is `(F - A) / (F - U)`.
Adaptive took more CPU time to pack at every size. Its largest relative
reduction in scheduled FLOPs occurred at 128 tokens.
