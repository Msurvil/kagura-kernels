# prefill-sparse-block-selector

A standalone C++20 library for choosing causal KV blocks during prefill and decode.
It keeps per-block summaries and returns block IDs. The caller retains the KV
cache and computes attention for the selected blocks and any unfinished tail.
The library uses only the standard library and CPU intrinsics. [MIT license](LICENSE).

## Usage

Link the CMake target `prefill::selector` after adding this directory with
`add_subdirectory`. For 128K tokens with 128-dimensional keys and 64-token blocks,
construct `prefill::Selector index(128, 64, 131072)`.

```cpp
#include <prefill/selector.hpp>
#include <array>
#include <cassert>

int main() {
    prefill::Selector index(2, 2, 10); // dimensions, block size, token capacity
    for (float x : std::array{2.f, 3.f, 8.f, 1.f, 4.f}) {
        const std::array key{x, 0.f};
        index.append(key);
        index.append(key);
    }
    const std::array q{1.f, -1.f};
    const auto ids = index.select_blocks(10, q, 1, 1, 1);
    assert(ids.size() == 3 && ids[0] == 0 && ids[1] == 2 && ids[2] == 4);
}
```

`select_blocks(query_pos, q, top_k_global, sink_blocks, local_window_blocks)`
uses an exclusive token cutoff. Block `i` covers `[i*B, (i+1)*B)` and becomes
eligible when fully appended and `(i+1)*B <= query_pos`. Pass `token_count()`
for the whole history or an earlier cutoff for a prefill row.

- The earliest sink blocks and most recent eligible window are mandatory.
  Overlaps count once. Up to K additional blocks come from the gap, ordered
  by descending FP64 score with lower IDs winning ties.
- The returned `std::span` contains unique IDs in increasing order. Copy it
  before another selection, `clear()`, or destruction. Serialize mutations
  and selections on each instance.
- Construction reserves all storage. Valid appends, scoring and selection
  allocate nothing. `clear()` reuses capacity. `summary(id)` makes an owning
  copy of the FP32 mean, minima, maxima and FP64 maximum token L2 norm.
- Keys and queries must contain D finite floats. Invalid inputs throw
  `std::invalid_argument`, capacity overflow throws `std::length_error` and
  an unavailable summary throws `std::out_of_range`.

## Scores and numerical guarantees

Optional final arguments select `prefill::Score` and `prefill::Backend`.
`score_blocks(q, out, score, backend)` writes one score per complete block
into a separate float or double buffer in block ID order.

- `Score::upper` (default) sums `max(q[d]*k_min[d], q[d]*k_max[d])`.
  The sign of each query coordinate chooses the maximizing endpoint.
  Each term dominates the corresponding product for **every** token.
  Starting from zero, rounding each multiply-add toward positive infinity
  preserves that inequality at every partial sum, including after cancellation.
  The result can be loose because different tokens can supply the extrema.
- `Score::centroid` computes `dot(q, k_mean)` with nearest rounding.
  Means use FP64 sums and a single conversion to FP32 after division.

`Backend::automatic` chooses AVX2/FMA when available. Forcing `Backend::avx2`
on an unsupported host throws. `Backend::scalar` provides the reference.
Each SIMD lane handles a separate block in a tile of 16, preserving the
scalar dimension order. FP32 uses fused operations. Two FP32 operands
multiply exactly in FP64, so the FP64 scalar multiply and add match FMA.
The calls restore the previous rounding direction. Use standard IEEE
nontrapping arithmetic with gradual underflow and dynamic rounding enabled.
Extreme FP32 scores can overflow to infinity.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The `oss-build-slot` prefix schedules
builds on the development host. Omit the prefix on systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/sparse_block_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPREFILL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For a multi-configuration MSVC build use `--config Release` when building
and `-C Release` with CTest. The combined sanitizer option uses GCC or Clang.
Set `-DPREFILL_ENABLE_AVX2=OFF` for a scalar-only build. The nine tests cover
streaming through 128K, descriptor values, bitwise score parity, per-token
integer bounds, causal Top-K, input limits and allocation counts.

## Release benchmark

The benchmark uses D=128, B=64, K=32, one sink and four local blocks.
It generates 32 queries and keys from a fixed seed. Each key adds independent
uniform noise to a shared random block center. Recall@32 measures overlap
with the 32 global blocks whose best token has the highest dense FP64 dot
product. Softmax preserves that ranking. Mandatory blocks are excluded
from both sets. Recall depends on the data.

Timings cover selection including masking, scoring and sorting. They exclude
index construction and dense evaluation. Each value is the median per-query
time over nine batches after warm-up. Both backends must return identical IDs.

Measured on Linux x86-64 with a Ryzen 7 5800X and GCC 13.3, single-threaded,
using FP64 scoring. The run produced checksum `5327380`.

| Context | Score | Scalar µs | AVX2 µs | Speedup | AVX2 queries/s | Recall@32 |
|---:|:---|---:|---:|---:|---:|---:|
| 8K | Upper | 11.23 | 2.89 | 3.89× | 346,170 | 79.10% |
| 8K | Centroid | 10.64 | 2.28 | 4.67× | 439,425 | 80.47% |
| 32K | Upper | 44.13 | 10.91 | 4.05× | 91,672 | 65.62% |
| 32K | Centroid | 42.68 | 8.61 | 4.96× | 116,159 | 66.70% |
| 64K | Upper | 85.16 | 20.80 | 4.09× | 48,070 | 57.52% |
| 64K | Centroid | 82.64 | 16.22 | 5.09× | 61,640 | 58.20% |
| 128K | Upper | 165.05 | 37.46 | 4.41× | 26,694 | 53.91% |
| 128K | Centroid | 161.41 | 29.48 | 5.48× | 33,926 | 54.88% |
