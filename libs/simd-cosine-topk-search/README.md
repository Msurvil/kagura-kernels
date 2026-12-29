# simd-cosine-topk-search

A dependency-free, MIT-licensed C++20 static library for exhaustive batched inner-product and cosine search. Four queries share each database load. Each query uses its own output row as a bounded min-heap. All four operations run without allocating memory.

## Use

Add the project with `add_subdirectory` and link `simd_cosine::simd_cosine`. The [public header](include/simd_cosine.hpp) defines the complete API.

```cpp
#include <simd_cosine.hpp>

int main() {
    using namespace simd_cosine;
    // Three database rows followed by one query, each with two components.
    float rows[] = {3, 4,  0, 1,  0, 0,  1, 0};
    l2_normalize_rows_f32(rows, 4, 2);
    Neighbor fp[2], quantized[2];
    auto width = topk_cosine_search_f32(rows, rows + 6, 3, 1, 2, 2, fp);

    std::int8_t codes[8];
    float scales[4];
    quantize_embeddings_i8(rows, 4, 2, codes, scales);
    auto width8 = topk_cosine_search_i8(codes, scales, codes + 6, scales + 3,
                                        3, 1, 2, 2, quantized);
    return width == 2 && width8 == 2 && fp[0].id == 0 && quantized[0].id == 0 ? 0 : 1;
}
```

- Supply contiguous row-major `N × D` and `Q × D` arrays with finite components. Any positive dimension works, including unaligned tails. Normalize both tables for cosine or skip that step for inner products. Zero rows stay zero.
- Allocate `Q × min(K, N)` neighbors. Search returns the row width. Each row is sorted by descending float score, with lower zero-based IDs first on ties. Any zero count or dimension makes search return zero without writing.
- INT8 stores one scale per vector (`max(abs(x)) / 127`) and nearest-even codes in `[-127, 127]`. Zero rows have scale zero. Positive scales are bounded below by the smallest positive float. Search ranks every integer dot product multiplied by both scales. Quantization can change the FP32 ranking.
- `Backend::Auto` checks CPU and OS support for AVX2 and FMA. Pass `Backend::Scalar` or `Backend::AVX2` as the last argument to select a path. Unsupported requests fall back to scalar. FP32 kernels use the same double-precision reduction order for bitwise parity under default IEEE rounding.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_cosine_search
./build-release/bench_cosine_search --scalar

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSIMD_COSINE_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

For MSVC multi-config builds, add `--config Release` when building and `-C Release` when testing. Combined ASan and UBSan require GCC or Clang. Use `-DSIMD_COSINE_ENABLE_AVX2=OFF` to build only the portable backend.

## Measurements

AMD Ryzen 7 5800X, GCC 13.3, Linux, `-O3`, one thread, Q = 16 and K = 10. Times are medians of seven warmed batches divided by Q. Preparation is excluded.

| N × D | Data | Scalar µs/query | AVX2 µs/query | AVX2 compute | AVX2 effective GB/s |
|---|---|---:|---:|---:|---:|
| 50,000 × 768 | FP32 | 5,598.0 | 2,017.7 | 38.06 GFLOP/s | 76.13 |
| 50,000 × 768 | INT8 | 5,216.4 | 632.7 | 121.38 GOP/s | 61.01 |
| 20,000 × 1,536 | FP32 | 4,347.6 | 1,677.9 | 36.62 GFLOP/s | 73.24 |
| 20,000 × 1,536 | INT8 | 4,101.7 | 470.2 | 130.68 GOP/s | 65.51 |

Compute counts two operations per component. Effective GB/s counts one logical database scan per query, including INT8 scales. Tiling and cache reuse reduce physical traffic.

INT8 recall@10 was **98.24%** (5,030/5,120) against FP32 on 2,048 normalized Gaussian vectors and 512 independent queries, D = 384, seed 42. Recall depends on the data.
