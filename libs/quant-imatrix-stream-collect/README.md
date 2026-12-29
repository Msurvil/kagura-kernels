# quant-imatrix-stream-collect

A standalone MIT C++20 library for importance-weighted post-training quantization.
Each named tensor estimates the uncentered second moment of every input channel,
`I[j] = sum_sq[j] / n_tokens`. It retains no activation batches and uses only the
standard library and optional CPU intrinsics.

## Collect and merge

Link `imatrix::imatrix` after adding this directory with CMake's `add_subdirectory`.
Pass contiguous row-major `[tokens, channels]` spans. BF16 inputs are raw 16-bit
patterns, with the same bit ordering as the upper half of an FP32 value.

```cpp
#include <imatrix/codec.hpp>

int main() {
    imatrix::Collector first, second;
    imatrix::Options options{.variance = true, .max_abs = true};
    auto& layer = first.add_tensor("proj", 3, options);
    constexpr float x[] = {-2, 0, 1, 2, 0, 3};
    layer.add(x);

    constexpr std::uint16_t y[] = {0x3f80, 0, 0xbf80};
    second.add_tensor("proj", 3, options).add_bf16(y);
    first.merge(second);

    auto bytes = imatrix::encode(first);
    auto restored = imatrix::decode(bytes);
    const auto& t = restored.at("proj");
    return t.importance(0) == 3 && t.diagnose().dead_channels.size() == 1 ? 0 : 1;
}
```

Use one collector per worker. Merging takes the union of names and requires equal
widths and options for each shared name. `a.merge(b)` updates `a`, while
`imatrix::merge(a, b)` returns a combined copy. Both forms also work on individual
tensors. The FP64 token count is capped at 2^53. A partial row, NaN, infinity or
count overflow throws before any update. Empty batches have no effect. Importance,
variance and diagnostics require observations.

## Numerical guarantees

| Summation | Per channel | Behavior |
| --- | ---: | --- |
| `Summation::exact` (default) | 96 bytes | Preserves all square bits across batch boundaries, merge orders and IMX1 round trips. Rounds the visible sum once to nearest FP64, ties to even. |
| `Summation::fp64` | 8 bytes | Matches a sequential `double x = input[i]; sum += x*x;` loop bit for bit. Merging already rounded sums can change the low bits. |

For example, squaring `[2^27, 1, 1, 1, 1]` gives an exact sum of `2^54 + 4`.
A sequential FP64 loop loses each unit and ends at `2^54`. The two modes let
callers choose which result they need. Both divide the visible sum by the count
in FP64. Use default IEEE round-to-nearest arithmetic with subnormals enabled.

Every finite FP32 square is a multiple of 2^-298. Exact mode stores that integer
in ten 64-bit words and uses two FP64 subtotals for FP32 squares. It saves a
subtotal whenever the next addition would round. The storage cost is independent
of the number of tokens. Successful batch calls allocate no heap memory.

Optional Welford tracking adds 16 bytes per channel for `mean()` and `m2()`.
`variance(j)` returns the population variance of the activations. The parallel
Welford merge includes the between-shard correction and is subject to ordinary
FP64 rounding. Optional `max_abs()` adds 8 bytes per channel. Disabled arrays
yield empty spans.

`diagnose()` lists zero-importance channels and flags `max / median > 1000`.
The median includes zeros and averages the middle pair for even widths. With
zero median the ratio is infinity if any channel is live, otherwise zero.

## IMX1 binary format

`write(stream, collector)` and `read(stream, limits)` work directly on binary
streams. `encode` and `decode` use byte buffers. All integers and IEEE doubles
are little-endian, with no padding. Each block below ends with its own u32
CRC32C over the preceding bytes of that block.

| Block | Fields in order |
| --- | --- |
| File header | ASCII `IMX1`, u16 version 1, u16 reserved 0, u32 tensor count |
| Tensor metadata | u16 name length, u16 flags, u32 width, u64 token count, name bytes |
| Tensor data | For each channel, sum followed by optional FP64 mean and M2, then optional FP64 max-abs |

Metadata and data alternate for each tensor. Names are unique, nonempty and
NUL-free. Flag bits 0, 1 and 2 select exact sums, Welford and max-abs.
A sequential sum occupies one FP64. An exact zero is byte `ff`. Other exact
integers use a one-byte starting offset, one-byte length and the shortest
contiguous slice of their 80 little-endian bytes containing all nonzero bytes.

The reader rejects unknown versions or flags, checksum errors, malformed records,
truncation and trailing data with `FormatError`. `DecodeLimits` defaults to
100,000 tensors, 16,777,216 total channels and 65,535 bytes per name.

## Build and verify

CMake 3.16+ and a C++20 compiler are sufficient. The commands below use the
workspace build scheduler. Omit the `oss-build-slot` prefix outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/imatrix_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DIMATRIX_SANITIZE=ON -DIMATRIX_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

On x86, automatic dispatch checks AVX2 and FMA support at runtime. Set
`IMATRIX_ENABLE_AVX2=OFF` for scalar-only builds. An explicit `Backend::avx2`
request on an unsupported host throws on a nonempty batch. Combined ASan and
UBSan builds use GCC or Clang.

## Benchmark

Single-threaded Linux x86-64 Release build on a Ryzen 7 5800X with GCC 13.3.
Each row is the median of seven 4,096 × 5,120 batches after one warmup.
Timing includes input validation and accumulation with both optional trackers
disabled. Construction, seeded input generation and parity checks are outside
the timed region. GB/s counts input bytes once in decimal units.

| Input | Sum | Backend | ms/batch | GB/s | Mvals/s |
| --- | --- | --- | ---: | ---: | ---: |
| FP32 | FP64 | Scalar | 11.948 | 7.021 | 1755.228 |
| FP32 | FP64 | AVX2/FMA | 7.244 | 11.581 | 2895.130 |
| BF16 | FP64 | Scalar | 14.716 | 2.850 | 1425.046 |
| BF16 | FP64 | AVX2/FMA | 4.379 | 9.577 | 4788.620 |
| FP32 | Exact | Scalar | 44.052 | 1.904 | 476.058 |
| FP32 | Exact | AVX2/FMA | 11.443 | 7.331 | 1832.651 |
| BF16 | Exact | Scalar | 28.707 | 1.461 | 730.533 |
| BF16 | Exact | AVX2/FMA | 6.452 | 6.501 | 3250.522 |
