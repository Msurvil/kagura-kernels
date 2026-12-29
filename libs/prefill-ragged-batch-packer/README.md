# prefill-ragged-batch-packer

A standalone C++20 library for packing variable-length prefill requests into
`[sum(seq_lens), D]` in request order. It copies or converts directly between
caller-owned buffers. All metadata and transfer calls are `noexcept` and allocate
no heap memory. The library has no third-party dependencies.

## Example

```cpp
#include <ragged/pack.hpp>
#include <array>

int main() {
    using ragged::fp8_e4m3;
    using ragged::status;
    constexpr std::array<ragged::index, 3> lengths{2, 0, 1};
    std::array<ragged::index, 4> cu{};
    std::array<ragged::index, 3> ids{}, positions{};
    if (ragged::build_metadata(lengths, cu, ids, positions) != status::ok) return 1;

    // B = 3, max_len = 2, D = 2. Zeros in the padded input are skipped by length.
    std::array<float, 12> padded{1, 2, 3, 4,  0, 0, 0, 0,  5, 6, 0, 0};
    std::array<fp8_e4m3, 6> packed{};
    std::array<float, 6> last{};
    const std::array<float, 3> scales{0.5f, 1.0f, 2.0f};
    ragged::options opt{};
    opt.row_scales = scales;
    if (ragged::pack_padded<float, fp8_e4m3>(cu, 2, 2, padded, packed, opt)
        != status::ok) return 2;
    if (ragged::unpack_last<fp8_e4m3, float>(cu, 2, packed, last, opt)
        != status::ok) return 3;
    return last == std::array<float, 6>{3, 4, 0, 0, 5, 6} ? 0 : 4;
}
```

Here `cu = [0,2,2,3]`, `ids = [0,0,2]`, and `positions = [0,1,0]`.
Use `build_offsets(lengths, cu)` alone to size the packed buffer before
allocating maps or to skip the maps altogether. The final offset is the token
count. Lengths, offsets and maps use signed 32-bit integers.

## Transfer contract

Specify `<source_type, destination_type>` and optionally pass `ragged::options`
as the final argument. Every transfer takes exactly `B+1` nondecreasing offsets
starting at zero and a positive row width `D`. All spans count elements.

| Call | Layout and behavior |
| --- | --- |
| `pack_padded(cu, D, max_len, src, packed)` | Reads the live prefix of each contiguous `[max_len, D]` request. |
| `unpack_padded(cu, D, max_len, packed, dst)` | Writes those prefixes and leaves padding unchanged. Zero-initialize `dst` if needed. |
| `pack_scattered(cu, D, views, packed)` | Reads one `std::span<const S>` per request with at least `seq_len * D` elements. |
| `unpack_scattered(cu, D, packed, views)` | Writes one `std::span<T>` per request. Empty views are valid for empty requests. |
| `unpack_last(cu, D, packed, dst)` | Writes `[B, D]` in O(B × D), zeroing rows for empty requests. |

Buffers must be disjoint wherever a call writes data. No SIMD alignment is
required. Invalid lengths, offsets, shapes, sizes, scales or backend choices
return a non-OK `status` before any output changes. `backend::automatic` uses
AVX2 when available, with scalar fallback. Set `opt.engine` to `backend::scalar`
for the reference or `backend::avx2` to require AVX2. Check `avx2_available()`
for runtime support.

- Same-type transfers preserve every bit of `float`, `bf16` (uint16) and
  `fp8_e4m3` (uint8), including NaN payloads.
- FP32 ↔ BF16 uses round-to-nearest, ties-to-even when narrowing. Narrowed NaNs
  retain their sign and upper payload and are quieted.
- FP32 ↔ FP8 uses E4M3FN with signed zero, subnormals spaced by 2⁻⁹, ties-to-even,
  saturation to ±448 including infinities, and signed NaN codes 0x7f/0xff.
  Packing or unpacking into FP8 encodes `x / scale`. Decoding multiplies by
  `scale`. Positive finite `row_scales[t]` in packed token order override the
  tensor-wide `scale` (default 1). Last-token extraction checks only selected
  scales. Other transfers ignore scales. Use the default IEEE floating-point
  environment for reproducible results.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. Link `ragged::ragged` via
`add_subdirectory`. The commands below use the workspace's build scheduler.
Omit the `oss-build-slot` prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/ragged_pack_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAGGED_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration builds on Windows, use `--config Release` when building
and `-C Release` when testing. Combined ASan/UBSan requires GCC or Clang with
Unix flags. Configure with `-DRAGGED_ENABLE_AVX2=OFF` to test the portable path.
The nine CTests cover metadata, exhaustive format codes, raw transfers, scatter,
quantization bounds, last rows, deterministic SIMD parity, bounds and allocation counts.

## Benchmark

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread pinned
with `taskset -c 2`. For B = 16 and D = 512 the lengths were
`32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 768, 1024, 2048`.

Packing **6,152 of 32,768 rows** saved **81.23%** of tensor storage. Including
49,284 bytes for offsets, sequence IDs and positions, BF16 went from 33,554,432
to 6,348,932 bytes (**81.08%** saved) and FP8 from 16,777,216 to 3,199,108
bytes (**80.93%** saved). These figures compare the two layouts independently.

| Padded / packed | Operation | Scalar µs | Scalar GB/s | AVX2 µs | AVX2 GB/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / BF16 | Pack | 1530.039 | 8.23 | 141.674 | 88.93 | 10.80× |
| BF16 / BF16 | Unpack | 1524.913 | 8.26 | 127.920 | 98.49 | 11.92× |
| BF16 / BF16 | Last | 4.044 | 8.10 | 0.242 | 135.28 | 16.70× |
| FP8 / FP8 | Pack | 762.778 | 8.26 | 60.516 | 104.10 | 12.60× |
| FP8 / FP8 | Unpack | 762.968 | 8.26 | 65.242 | 96.56 | 11.69× |
| FP8 / FP8 | Last | 2.099 | 7.81 | 0.108 | 151.11 | 19.36× |
| FP32 / BF16 | Pack | 2324.727 | 8.13 | 350.222 | 53.96 | 6.64× |
| FP32 / BF16 | Unpack | 850.886 | 22.21 | 228.348 | 82.76 | 3.73× |
| FP32 / BF16 | Last | 2.288 | 21.49 | 0.393 | 125.00 | 5.82× |
| FP32 / FP8 | Pack | 6485.916 | 2.43 | 761.223 | 20.69 | 8.52× |
| FP32 / FP8 | Unpack | 2488.767 | 6.33 | 390.162 | 40.37 | 6.38× |
| FP32 / FP8 | Last | 6.602 | 6.20 | 1.055 | 38.83 | 6.26× |

Each entry is the median of nine samples after three warm-ups, with five calls
per sample (1,000 for last rows). Timing includes validation and dispatch,
excluding allocation and metadata construction. FP8 conversion uses scale 0.25.
GB/s counts live tensor bytes read plus written per second in decimal units.
Repeated buffers benefit from cache reuse. Speedups compare against scalar
reference loops compiled with auto-vectorization disabled.

## License

MIT. See [LICENSE](LICENSE).
