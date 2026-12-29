# quant-lora-fold-requant

A standalone MIT C++20 library for merging low-rank adapters into packed weights.
Each output block is quantized once, after all adapters have been applied in
order. Input and output formats can differ. No heap allocation occurs in the
library.

```text
X[i,j] = dequant(W)[i,j] + sum_m (alpha_m / rank_m) * dot(B_m[i,:], A_m[:,j])
```

## Use

Link the CMake target `qlfr::qlfr`. Matrices and adapters are contiguous and
row-major. The caller owns all buffers. This example merges into an existing
MXFP8 matrix in place.

```cpp
#include <qlfr/fold.hpp>
#include <array>
#include <vector>

qlfr::Result merge(std::span<std::uint8_t> weights, std::size_t n, std::size_t k,
                   std::span<const float> b, std::span<const float> a) {
    constexpr auto format = qlfr::Format::mxfp8;
    const qlfr::Matrix base{n, k, format, weights};
    const std::array adapters{qlfr::Adapter{16, 24.0f, b, a}}; // B[n,16], A[16,k]
    const qlfr::Options options{32};
    std::vector<float> tile(qlfr::scratch_elements(n, k, options.tile_rows));

    const auto preview = qlfr::estimate(base, adapters, format, tile, options);
    if (!preview) return preview;
    return qlfr::fold(base, adapters, {format, weights}, tile, options);
}
```

- `estimate` runs the complete fold without writing weights. Only scratch
  changes. Omit it for a single pass. Check `result.status` on failure.
- Append adapters with independent ranks and signed alphas to the array.
  An empty span performs format conversion alone. For separate output,
  allocate exactly `encoded_size(target, n, k)` bytes. Sizes of zero indicate
  invalid dimensions, formats or overflow.
- Exact same-format aliasing of input and output is supported. Other writable
  spans must be disjoint from inputs and one another. Shapes and spans are
  checked up front. Non-finite data or FP32 overflow encountered during a
  fold can leave earlier blocks written. Use a preview first if that matters.
- For `n > tile_rows`, scratch holds `tile_rows * k` floats. Otherwise the
  library streams one block at a time using `min(32, k)` floats. The reported
  peak counts active tile storage plus fixed arrays for 32 merged floats,
  34 packed bytes and 32 temporary MX codes when encoding MX. It excludes
  input/output buffers, adapter storage, scalar locals and compiler overhead.
- Runtime dispatch selects AVX2/FMA when available. `Kernel::scalar` and
  `Kernel::avx2_fma` force a path. An unavailable requested kernel returns
  `unsupported_kernel`. Both paths use FP32 fused multiply-adds in rank order
  and one fused scaled add per adapter. Use default IEEE rounding and gradual
  underflow for reproducibility.

## Packed blocks and scale selection

Each row starts a new block sequence. The last block is zero-padded on write.
Only logical values contribute to scale selection and metrics. The public
`quantize_block` and `dequantize_block` functions handle 1–32 values.

| Format | Bytes per 32 weights | Layout in increasing byte order |
| --- | ---: | --- |
| MXFP4 | 17 | E8M0 scale, then 16 E2M1 pairs with the earlier value in the low nibble |
| MXFP8 | 33 | E8M0 scale, then 32 E4M3FN values |
| Q8_0 | 34 | Little-endian binary16 scale, then 32 signed two's-complement bytes |

MX uses the multiplier `2^(scale_byte - 127)`. Scale byte 255, E4M3FN NaNs,
non-finite half scales and values outside finite FP32 are rejected on decode.
The encoder chooses the lowest squared error over finite reconstructions.
MX searches from the first covering grid toward finer grids until clipping
alone rules out improvement. Q8_0 searches representable half scales of
both signs, allowing code −128 at either extreme. It skips dominated scales
where doubling every code and halving the scale gives identical values.
MX midpoint ties round to even and Q8_0 code ties round away from zero.

## Fidelity

Metrics are reduced in row order using double precision. Let X be the merged
FP32 tensor, W the decoded base and Y the decoded output. Cosine and maximum
absolute error compare X with Y. Two zero tensors have cosine 1 and a single
zero tensor gives 0. SQNR is `10 log10(sum(X²) / sum((X - Y)²))` in dB.
The before value uses W in place of Y. Delta is the improvement over leaving
the base unchanged. Zero error gives positive infinity and equal errors give
zero delta.

Nine tests cover the wire formats, exhaustive scale enumeration, a separate
dense FP32 reference for all format pairs, stacking, dry runs, kernel parity,
bounds, allocation counts and metrics. The dense fixture requires cosine
at least 0.999 for MXFP8 and Q8_0. Its MXFP4 bounds are cosine at least 0.98
and maximum absolute error at most 0.5. Real errors depend on the tensor.

## Build and verify

Use CMake 3.20 or newer with a C++20 compiler. The commands below use the
repository's build-slot wrapper. On systems without it, invoke CMake and
CTest directly. For multi-configuration builds, select Release with
`--config Release` and `-C Release`. Set `-DQLFR_ENABLE_AVX2=OFF` to build
only the scalar path.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/lora_fold_bench 3

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQLFR_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

## Benchmark

Single-threaded, 5120 × 2304, 32 rows per tile, one adapter with alpha equal
to rank. The benchmark generates seeded packed weights and FP32 adapters
outside the timer. It measures a same-format fold with metrics into a separate
output buffer. MB/s counts packed input plus packed output bytes divided by
elapsed seconds and 1,000,000. The optional argument is the repetition count.

Measured medians of three Release runs on Linux x86-64, 5800X CPU,
GCC 13.3, AVX2/FMA. Peak KiB is algorithm scratch, independent of rank.

| Format | Rank | ms | MB/s | Peak KiB | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 | 16 | 302.45 | 41.44 | 288.19 | 0.99871127 |
| MXFP4 | 32 | 304.49 | 41.16 | 288.19 | 0.99800116 |
| MXFP8 | 16 | 145.08 | 167.71 | 288.19 | 0.99973975 |
| MXFP8 | 32 | 155.25 | 156.72 | 288.19 | 0.99971127 |
| Q8_0 | 16 | 2615.36 | 9.58 | 288.16 | 0.99999488 |
| Q8_0 | 32 | 2458.01 | 10.20 | 288.16 | 0.99999483 |
