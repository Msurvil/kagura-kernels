# train-trace-token-pack-ffd

Pack tokenized SFT examples into fixed-length training bins with deterministic
placement and independent causal attention per document. This MIT C++20 library
uses only the standard library. Contexts from 1 to 32,768 tokens are supported,
including 4K, 8K, 16K and 32K.

## Use

Add this directory with `add_subdirectory` and link `token_pack::token_pack`.
The packer owns the plan. The caller owns the inputs and can reuse one output bin.

```cpp
#include <token_pack/tensors.hpp>

int main() {
    using namespace token_pack;
    const std::int32_t a[]{10, 11, 12}, b[]{21, 22};
    const std::uint8_t ma[]{0, 1, 1}, mb[]{0, 1};
    const Example examples[]{{a, ma}, {b, mb}};
    Packer p;
    Tensors t;
    p.reserve(2);
    t.reserve(8192);
    p.pack(examples, {8192, Algorithm::FirstFitDecreasing});
    p.emit_bin(0, examples, t, 0);
    // Real positions are [0,1,2,0,1]. Boundaries are [0,3,5].
    return t.attention_allowed(3, 2) || t.next_token_loss_enabled(2);
}
```

For a large corpus, call `pack_lengths` with a span of 32-bit unsigned lengths.
Iterate indices in `[0, bin_count())`. Each `bin(i)` lists source indices, offsets,
segment lengths and original lengths in packed order. Views expire on repacking
or reservation. For `emit_bin`, supply the original examples in the same order,
with storage separate from the output. Planning rejects empty examples, invalid
options and mismatched ID/mask lengths. Emission checks source count, referenced
lengths and binary mask values for the selected bin.

## Boundaries and labels

| Output | Real tokens | Padding |
| --- | --- | --- |
| `input_ids[L]` | Original signed 32-bit IDs | Caller pad ID, default 0 |
| `position_ids[L]` | 0 through segment length minus one | 0 |
| `doc_ids[L]` | Bin-local segment number starting at 0 | −1 |
| `loss_mask[L]` | Original byte, 1 for assistant and 0 for prompt | 0 |
| `cu_seqlens` | Signed 32-bit prefix sums from 0 to the real token count | Excluded |

`attention_allowed(q,k)` requires two real tokens with equal document IDs and
`k <= q`. Pass `false` as the third argument for full attention inside each block.
For variable-length attention, pass only the first `cu_seqlens.back()` tokens
with these boundaries and enable causality. Keep bins separate because IDs
restart in each bin. For shifted labels, `next_token_loss_enabled(q)` checks
the mask at `q+1` and excludes predictions across a boundary.

## Placement and conservation

Select `Algorithm::FirstFitDecreasing` (default), `Algorithm::BestFitDecreasing`
or `Algorithm::NextFit` through `Options::algorithm`.
FFD and BFD sort by descending length, breaking ties by source index then offset.
FFD descends a maximum-capacity segment tree to find the earliest fit. BFD
uses an ordered set to find the tightest fit, preferring the earliest bin on ties.
For N retained segments both take O(N log N) placement time and O(N) space,
plus a linear scan of the inputs. `NextFit` streams in source order and keeps
only the current bin open. Emitting a bin costs O(L).

An in-range example is always stored verbatim in one bin. Set `Options::oversize`
to one of three `Oversize` policies for longer inputs.

- `split_stride` (default) partitions a source into disjoint consecutive chunks.
  Stride 0 uses L. An explicit stride of 1 through L sets the chunk length and
  step. Each chunk starts a new attention block. Sort by source offset to
  reconstruct the original, including the final short chunk.
- `truncate` retains exactly the first L tokens and counts the removed suffix.
- `drop` excludes the whole source and counts its tokens.

`stats()` reports 64-bit counts with `input_tokens = useful_tokens +
truncated_tokens + dropped_tokens`. Efficiency is `useful_tokens / (bins × L)`,
or zero for no bins. It depends on the length distribution. Reserve the maximum
post-split segment count on `Packer` and L on `Tensors` for allocation-free
repeated packing and emission. The packer recycles ordered-set nodes.

## Build and verify

Use CMake 3.21 or newer. Linux builds were tested with GCC 13 and Clang 18.
On Windows select MSVC 19.44 and build with `--config Release`. The sanitizer
option requires GCC or Clang with ASan and UBSan. Outside this workspace omit
the `oss-build-slot` wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DTOKEN_PACK_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
./build-rel/pack_ffd_bench
```

The eight tests include randomized parity against linear bin scans, per-token
conservation, standalone versus packed attention, repeatability, invalid input,
32K boundaries, 64-bit totals and a counter for C++ heap allocations.

## Measured benchmark

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread, seed 20260913.
Each stage reports the median of five runs after a warmup on 100,000 sources.
Log-normal lengths have median 1,024 and log standard deviation 1.1. The power
law has density proportional to `x^(-1.6)` from 128 to 32,768. Lengths are rounded
and capped at 32K, then split at L. Total useful tokens were 186,245,825 and
163,668,094 respectively.

FFD and BFD produced equal bin counts on these workloads. Stream is NextFit.
Pad allocates one full bin per segment. Each timing column lists **FFD / BFD /
stream** in that order.

| Workload | L | FFD/BFD fill | Stream fill | Pad fill | Plan ms | Emit ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Log-normal | 8192 | 99.996% | 82.052% | 21.908% | 12.822 / 9.572 / 0.958 | 80.75 / 70.28 / 73.83 |
| Log-normal | 16384 | 99.996% | 86.222% | 11.301% | 11.140 / 8.408 / 0.771 | 71.71 / 71.01 / 72.31 |
| Log-normal | 32768 | 99.996% | 91.320% | 5.684% | 11.283 / 8.144 / 0.690 | 74.71 / 75.34 / 72.62 |
| Power-law | 8192 | 99.950% | 82.743% | 18.589% | 11.624 / 9.160 / 0.974 | 63.47 / 63.94 / 64.79 |
| Power-law | 16384 | 99.965% | 81.989% | 9.802% | 11.460 / 8.597 / 0.780 | 64.77 / 64.13 / 65.35 |
| Power-law | 32768 | 99.975% | 85.410% | 4.995% | 11.446 / 8.334 / 0.686 | 66.12 / 66.05 / 65.67 |

Planning processed 7.80–8.98 million sources/s for FFD and 10.45–12.28 million
for BFD. Emission reused one output bin and overlapping source views into a
5 MiB pool. Its 2.31–2.65 billion useful tokens/s measures in-memory tensor
construction, excluding corpus I/O and device transfers.
