# quant-outlier-channel-split

A standalone C++20 library for finding high-magnitude channels, splitting row-major matrices and running mixed-precision GEMV. It has no external dependencies. The [MIT license](LICENSE) applies.

## Build and test

Use CMake 3.20 or later with GCC, Clang or MSVC 19.44. The default build includes nine CTests and the benchmark.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel --output-on-failure -j1
./build-rel/outlier_split_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DOCS_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan --output-on-failure -j1
```

For a multi-configuration generator, add `--config Release` to the build and `-C Release` to CTest. The sanitizer option targets GCC and Clang on Unix. Set `OCS_ENABLE_AVX2=OFF` to build only the scalar implementation. To embed the library, use `add_subdirectory` and link `ocs::ocs`. Set `OCS_BUILD_BENCH=OFF` and `BUILD_TESTING=OFF` to omit the executables.

## Using the split

```cpp
#include <ocs/split.hpp>
#include <array>
#include <vector>

int main() {
    constexpr std::array weights{7.f, 100.f, -8.f, 0.f, -2.f,
                                -8.f,   1.f,  0.f, 7.f, -1.f};
    constexpr std::array x{1.f, 2.f, 3.f, 4.f, 5.f};
    const ocs::MatrixView w{weights, 2, 5};
    const auto map = ocs::detect_channels(w, {.top_pct = 20});
    const auto packed = ocs::repack(w, map);  // FP16 and Q4
    std::vector<float> out(map.outlier_indices().size());
    std::vector<float> bulk(map.bulk_indices().size());
    std::vector<float> y(w.rows);

    // Reuse the buffers and packed matrix for each new input.
    ocs::split_channels(map, x, out, bulk);
    ocs::split_gemv(packed, out, bulk, y);
    return y[0] == 173.f && y[1] == 17.f ? 0 : 1;
}
```

`Channels(D, indices)` also accepts an explicit set of unique column IDs. It sorts them and builds the sorted complement. `split_channels` and `restore_channels` permute one or more rows bit for bit, including signed zeros. Supply three disjoint spans. Conversion to 16-bit floats and low-bit codes is lossy. `unpack` reconstructs FP32 weights in the original column order.

## Selection

Pass weights or activation observations as `[rows, D]`. Optional calibration in `detect_channels(weights, rule, activations)` has shape `[M, D]`. Use `score_channels` once and `select_channels` for each cutoff to reuse the statistics.

For column j, let p be its maximum absolute sample and v its population variance times the mean squared calibration activation (unit weight by default). Compute z from the mean and population standard deviation of the D peaks, and r by dividing p by the median peak. The score is

```text
max(0, z) + max(0, r - 1) + max(0, sqrt(v / mean(v)) - 1)
```

Zero spread and zero mean variance contribute zero. A zero median falls back to the mean peak, with r = 1 for all-zero input. The default selects the top 1%. `top_pct` ranges from 0 to 100 and selects `ceil(D * top_pct / 100)` channels, breaking ties by lower column ID. Use `{.selection = ocs::Selection::threshold, .tau = 3.0}` for scores greater than or equal to a nonnegative threshold.

## Storage and execution

- The packed object owns the weight payload and the map. The two arrays of 32-bit indices total `4D` bytes. For K outliers, B = D − K and b = 4 or 2, the payload occupies `N * (2K + ceil(B*b/8) + 4*ceil(B/32))` bytes. `storage_bytes()` adds the indices to `payload_bytes()`. Both exclude object and allocator overhead.
- Outliers round to nearest even. To change either format, pass a third argument such as `{ocs::OutlierFormat::bf16, ocs::BulkFormat::q2}` to `repack`.
- Each row of compacted bulk weights has one FP32 scale per block of up to 32. With h = 2^(b−1), the scale is `max(0, max(w)/(h-1), -min(w)/h)`. Round w/scale to nearest with ties away from zero, clamp to [−h, h−1] and store the integer plus h, low bits first. All-zero blocks have zero scale and codes. Only the final byte of each row may contain unused bits.
- GEMV expands weights as it consumes them. Both kernels accumulate FP32 products into eight lanes, using `j % 8` within each partition, outliers first. Adjacent pairs reduce in a fixed tree with contraction disabled. Automatic dispatch checks AVX2 support on x86-64. Force `Kernel::scalar` or `Kernel::avx2` for comparison. An unavailable explicit AVX2 request throws `std::runtime_error`.
- Matrix dimensions must be positive, D must fit a 32-bit index, and inputs must be finite. Invalid shapes, indices, scores or packing inputs throw `std::invalid_argument`. An outlier that rounds to infinity throws `std::overflow_error`. Keep the GEMV output separate from both input spans. The valid split and GEMV paths allocate no heap memory.

## Benchmark

The benchmark uses one 2304 × 5120 matrix and one input vector generated with `std::mt19937` seed 20261229. Samples are uniform in [−1, 1). It multiplies 52 distinct columns (1% rounded up) by factors from 20 to 50. Only the retention percentage changes. The benchmark checks exact recovery of those columns at 1%, deterministic repacking and bitwise GEMV parity at every cutoff.

Repack throughput counts input FP32 MB per second, including output allocation and excluding detection. GEMV throughput counts packed weight GB per second with the input already split. Units are decimal. Timings use a warm-up and the median of five repacks or eleven batches of five GEMVs. Uniform Q4 uses identical blocks without index tables. Split sizes include both tables.

`ocs::measure` in `<ocs/metrics.hpp>` accumulates in double over every element. SQNR is `10 log10(sum(ref²) / sum((ref - estimate)²))` and cosine is the normalized dot product. Exact matches return positive infinite SQNR and cosine 1. Otherwise a zero norm gives cosine 0, and a zero reference gives negative infinite SQNR. Weight quality uses the original FP32 matrix as reference. Output quality uses dense double-precision dot products rounded to FP32.

### Measured results

Single-threaded Linux x86-64 run on a Ryzen 7 5800X with GCC 13.3 Release and AVX2. The 1% FP16/Q4 split recovered all 52 amplified columns. It gained **16.86 dB** in weight SQNR and **17.03 dB** in output SQNR for **2.59%** more storage. Retaining another 51 columns added only 0.044 dB to weight SQNR. Output quality peaked at 1% for this input.

| Retained | K | Bytes | Extra bytes | Overhead | Repack ms | MB/s | GEMV ms | GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform Q4 | 0 | 7,372,800 | 0 | 0% | 54.544 | 865.11 | 0.9349 | 7.886 |
| 0.5% | 26 | 7,483,136 | 110,336 | 1.4965% | 55.985 | 842.83 | 0.9644 | 7.738 |
| 1.0% | 52 | 7,563,776 | 190,976 | 2.5903% | 56.393 | 836.73 | 0.9776 | 7.716 |
| 1.5% | 77 | 7,642,112 | 269,312 | 3.6528% | 57.131 | 825.92 | 0.9719 | 7.842 |
| 2.0% | 103 | 7,722,752 | 349,952 | 4.7465% | 56.937 | 828.74 | 0.9736 | 7.911 |

All changes below are relative to uniform Q4, computed before rounding.

| Retained | Weight SQNR (dB) | Lift (dB) | Weight cosine | Cosine gain | Output SQNR (dB) | Lift (dB) | Output cosine | Cosine gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform Q4 | 18.287235 | 0 | 0.992559963 | 0 | 18.145168 | 0 | 0.992307227 | 0 |
| 0.5% | 21.349597 | 3.062361 | 0.996331318 | 0.003771355 | 21.082443 | 2.937275 | 0.996099752 | 0.003792526 |
| 1.0% | 35.144619 | 16.857384 | 0.999847132 | 0.007287169 | 35.175018 | 17.029849 | 0.999848162 | 0.007540935 |
| 1.5% | 35.166037 | 16.878802 | 0.999847885 | 0.007287922 | 35.043921 | 16.898752 | 0.999843930 | 0.007536704 |
| 2.0% | 35.188389 | 16.901154 | 0.999848665 | 0.007288702 | 35.008915 | 16.863747 | 0.999842273 | 0.007535047 |
