# quant-fp16-bf16-e4m3-cvt

A dependency-free C++20 library for all 20 directed conversions between FP32,
IEEE FP16, BF16, FP8 E4M3 and FP8 E5M2. Each direction has a constexpr scalar
reference and an eight-lane AVX2 kernel. Conversion uses no heap storage.

## Use

Add the repository with `add_subdirectory` and link `fp_cvt::fp_cvt`. For just
the scalar reference, include `fp_cvt/scalar.hpp` without linking the library.

```cpp
#include <fp_cvt/convert.hpp>

int main() {
    using enum fp_cvt::format;
    static_assert(fp_cvt::convert_one<fp16, fp32>(1.0f) == 0x3c00);
    float input[] = {0.0f, -0.0f, 1.0f, -2.5f, 0.125f, 16.0f, 32.0f, 448.0f, 512.0f};
    std::uint8_t encoded[9];
    if (!fp_cvt::convert<e4m3, fp32>(input, encoded, 9)) return 1;
    return encoded[8] == 0x7e ? 0 : 1;
}
```

The template arguments are destination then source. The runtime overload is
`convert(from, source, to, destination, count, path)`. Use `storage_t<F>` for
elements and `width(F)` for their size in bytes.

| Format | Storage | Smallest positive subnormal | Largest finite |
|---|---|---:|---:|
| FP32 | `float` | 2⁻¹⁴⁹ | (2 − 2⁻²³) × 2¹²⁷ |
| FP16 | `std::uint16_t` | 2⁻²⁴ | 65504 |
| BF16 | `std::uint16_t` | 2⁻¹³³ | (2 − 2⁻⁷) × 2¹²⁷ |
| E4M3 | `std::uint8_t` | 2⁻⁹ | 448 |
| E5M2 | `std::uint8_t` | 2⁻¹⁶ | 57344 |

Supply non-overlapping arrays with room for `count` elements each. Only normal
element alignment is required. Zero-length calls accept null pointers. Invalid
formats or backends, byte-count overflow, missing buffers for nonzero counts
and unavailable forced SIMD return `false` without writing the destination.

Both bulk overloads default to `backend::automatic`. On x86, CPUID and XCR0
checks select AVX2 when F16C and OS support for XMM/YMM state are present.
Other hosts use scalar conversion. Pass `backend::scalar` or `backend::avx2`
to force a path. Query `avx2_available()` for support. Up to seven trailing
values use the scalar reference. Only the SIMD translation unit needs AVX2
build flags.

## Numerical behavior

- Finite inputs widen exactly to binary32. A single round-to-nearest, ties-to-even
  step produces the destination, including subnormals and signed zero.
- FP16, BF16 and E5M2 preserve infinities and overflow to signed infinity.
  E4M3 uses bias 7 with finite values in the top exponent. It saturates overflow
  and infinities to signed 448. Only `0x7f` and `0xff` encode NaNs.
- Cross-format conversions quiet NaNs, keep their sign and copy the high
  fraction bits that fit. E4M3 has one NaN per sign. Same-format copies
  preserve every bit.
- The rounding mode does not affect results. F16C operations temporarily mask
  exceptions and restore MXCSR, including existing exception flags.

## Build and verify

Use CMake 3.20 or newer and a C++20 compiler. The optional `oss-build-slot`
prefix limits concurrent local builds. Omit it if unavailable.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/fp_cvt_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DFP_CVT_SANITIZE=ON -DFP_CVT_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

With a multi-configuration generator, pass `--config Release` to the build and
`-C Release` to CTest. The sanitizer option uses GCC or Clang. Configure with
`-DFP_CVT_ENABLE_AVX2=OFF` to test a scalar-only build.

The eight tests check scalar examples, all 65,536 FP16 and BF16 encodings
and all 256 encodings of each FP8 format, rounding midpoints and their
neighbors, deterministic random inputs, buffer boundaries, dispatch errors,
MXCSR and heap allocation counts. On a supported host the exhaustive test
forces AVX2 and compares every destination bit against the scalar result.

## Benchmark

The single-threaded benchmark generates a fixed-seed sequence in [−8, 8)
and converts it to the source format. Each pair reads a 16 MiB source array
and writes the same number of elements. It compares outputs before timing,
then reports the median of five passes. GB/s counts input plus output bytes
in decimal units. Speedup divides scalar time by AVX2 time. The last column
measures hot eight-value calls including dispatch, averaged over 100,000
calls per sample.

Measured on a Ryzen 7 5800X, Linux x86-64, GCC 13.3 Release. Results vary
with CPU, memory traffic and input distribution.

| Pair | Scalar Gval/s | AVX2 Gval/s | AVX2 GB/s | Speedup | ns/8 |
|---|---:|---:|---:|---:|---:|
| FP32 → FP16 | 0.859 | 5.512 | 33.07 | 6.42× | 10.91 |
| FP32 → BF16 | 1.324 | 5.657 | 33.94 | 4.27× | 7.07 |
| FP32 → E4M3 | 0.803 | 2.674 | 13.37 | 3.33× | 9.75 |
| FP32 → E5M2 | 0.853 | 2.501 | 12.51 | 2.93× | 9.91 |
| FP16 → FP32 | 1.042 | 3.743 | 22.46 | 3.59× | 11.10 |
| FP16 → BF16 | 0.757 | 5.694 | 22.78 | 7.53× | 11.09 |
| FP16 → E4M3 | 0.566 | 2.672 | 8.02 | 4.72× | 11.08 |
| FP16 → E5M2 | 0.644 | 2.451 | 7.35 | 3.81× | 11.33 |
| BF16 → FP32 | 1.555 | 3.998 | 23.99 | 2.57× | 6.50 |
| BF16 → FP16 | 0.692 | 6.326 | 25.31 | 9.14× | 13.37 |
| BF16 → E4M3 | 0.662 | 2.234 | 6.70 | 3.37× | 11.75 |
| BF16 → E5M2 | 0.680 | 2.055 | 6.17 | 3.02× | 11.73 |
| E4M3 → FP32 | 1.159 | 3.985 | 19.92 | 3.44× | 6.55 |
| E4M3 → FP16 | 0.927 | 6.814 | 20.44 | 7.35× | 9.63 |
| E4M3 → BF16 | 0.905 | 6.581 | 19.74 | 7.27× | 6.72 |
| E4M3 → E5M2 | 0.765 | 1.773 | 3.55 | 2.32× | 9.67 |
| E5M2 → FP32 | 1.222 | 4.058 | 20.29 | 3.32× | 9.50 |
| E5M2 → FP16 | 0.856 | 7.797 | 23.39 | 9.11× | 9.46 |
| E5M2 → BF16 | 0.881 | 6.959 | 20.88 | 7.90× | 9.45 |
| E5M2 → E4M3 | 0.736 | 2.596 | 5.19 | 3.53× | 9.87 |

## License

[MIT](LICENSE)
