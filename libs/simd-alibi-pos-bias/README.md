# simd-alibi-pos-bias

A dependency-free, MIT-licensed C++20 static library for applying ALiBi or T5 relative bias to one attention query across multiple heads. The kernels update scores in place, fuse an optional tanh softcap, and write masked keys as negative infinity. No heap allocation is required.

## Build and test

Use CMake 3.21+ and a C++20 compiler. GCC, Clang and MSVC have separate build flags for the AVX2/FMA translation unit. These commands use a single-configuration generator.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_pos_bias
```

For ASan and UBSan with GCC or Clang, run the following from the project root.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPOS_BIAS_SANITIZERS=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j2 --output-on-failure
```

## Use

Add this directory with `add_subdirectory` and link the `simd_alibi_pos_bias` target. The [public header](include/simd_alibi_pos_bias.hpp) lists all arguments and defaults.

```cpp
#include <simd_alibi_pos_bias.hpp>

void process(float* scores, const float* t5_weights, bool use_t5) {
    constexpr std::size_t heads = 32, length = 512, query = 500, window = 128;
    if (use_t5) {
        pos_bias::apply_t5_bias_f32(scores, heads, query, length, t5_weights,
                                    false, 32, 128, window, 30.0f);
    } else {
        float slopes[heads];
        pos_bias::alibi_slopes(heads, slopes);  // Can be reused across queries.
        pos_bias::apply_alibi_causal_f32(scores, heads, query, length, slopes,
                                         window, 30.0f);
    }
}
```

- Supply contiguous, non-overlapping `scores[heads][kv_len]` and `slopes[heads]` or `weights[heads][num_buckets]`. No SIMD alignment is required. Keys start at zero.
- ALiBi computes `fma(-slope, query - key, score)`. Causal kernels keep keys through the query. A positive window W keeps distances below W, including distance zero. Bidirectional T5 uses absolute distance. A zero window disables the distance limit.
- T5 uses `key - query`. The scalar `t5_relative_position_bucket` and eight-lane `t5_relative_position_bucket8` map future keys to zero in causal mode. The causal score kernel masks them. Bidirectional mode assigns positive offsets to the upper half. Each direction requires at least two buckets and `max_distance > floor(buckets_per_direction / 2)`.
- A positive finite cap applies `cap * tanh((score + bias) / cap)` to visible keys only. Zero disables it. Float rounding limits absolute accuracy at large caps. The test sweep measured a maximum error of 9.54e-7 against double precision through cap 30 and zero against the rounded float reference through cap 100.
- `Backend::Auto` and `Backend::AVX2` use AVX2/FMA when `avx2_available()` is true, with scalar fallback. Use `Backend::Scalar` to compare or configure `-DPOS_BIAS_AVX2=OFF` for a portable scalar-only build. T5 reuses tiles of 256 bucket IDs across heads. Configurations with more than 64 logarithmic transitions per direction use scalar magnitude lookup to bound scratch space.

## Measurements

GCC 13.3, Release `-O3`, AMD Ryzen 7 5800X, one thread, 32 heads, causal query at the last key, no window. Each cell gives **median µs per call / effective GB/s**. Throughput counts one score read and write (8 bytes per key per head). Input resets and five warm-up calls are excluded. Caches can serve these buffers. The benchmark also prints scalar measurements.

| KV length | AVX2 ALiBi | AVX2 T5 | ALiBi + cap 30 | T5 + cap 30 |
|---:|---:|---:|---:|---:|
| 512 | 1.03 / 127.25 | 3.69 / 35.52 | 20.75 / 6.32 | 27.82 / 4.71 |
| 4096 | 8.12 / 129.13 | 12.67 / 82.76 | 166.42 / 6.30 | 170.38 / 6.15 |
| 16384 | 32.51 / 129.02 | 45.79 / 91.60 | 669.70 / 6.26 | 666.47 / 6.29 |
