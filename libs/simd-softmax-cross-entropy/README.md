# simd-softmax-cross-entropy

A zero-dependency C++20 static library for token scoring and quantization checks.
It accepts contiguous FP32 logits, normalizes with a running maximum, and reduces
in FP64. Valid kernel calls allocate no heap memory. [MIT license](LICENSE).

## Build and test

Use CMake 3.21+ and a C++20 compiler. Only the SIMD translation unit is compiled
with AVX2/FMA flags. Runtime CPU and OS checks select the scalar fallback when
needed. Use `-DSIMD_CE_ENABLE_AVX2=OFF` for a scalar-only build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_logit_metrics

# GCC or Clang on Linux
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSIMD_CE_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

With MSVC and a multi-configuration generator, pass `--config Release` to
`cmake --build` and `-C Release` to CTest. For an existing CMake project, add
this directory with `add_subdirectory` and link `simd_softmax_cross_entropy`.

## Usage

```cpp
#include <simd_softmax_cross_entropy.hpp>
#include <iostream>

int main() {
    using namespace simd_ce;
    const float ref[] = {1.1f, -0.4f, 2.7f, 0.0f};
    const float cand[] = {1.0f, -0.5f, 2.75f, 0.0f};
    float logp[4];
    log_softmax_fp32(ref, logp, 4);
    const double nll = cross_entropy_token(ref, 4, 2);

    PplAccumulator stream;
    stream.add_nll(nll, 3);                  // 3 source bytes
    stream.add_token(ref, 4, -100, 0, -100); // ignored target
    const auto m = compare_logit_distributions(ref, cand, 4);
    std::cout << stream.perplexity() << ' ' << stream.bits_per_byte()
              << ' ' << m.kl_ref_cand << ' ' << m.js_divergence << '\n';
}
```

- Rows must be nonempty and finite. Log-softmax allows exact in-place output.
  Cross-entropy computes the target loss directly in FP64, before FP32 output
  rounding. Ignored targets return zero. Use `add_token` to exclude them from
  both counts. Invalid rows throw `std::invalid_argument` and out-of-range
  targets throw `std::out_of_range`.
- The stream uses compensated summation. PPL is `exp(mean_nll())` and can
  overflow to infinity. Bits per byte is total NLL divided by source bytes and
  by ln(2). Supply byte counts for every included token when using this metric.
  A zero denominator gives NaN.
- Both KL directions and equal-weight Jensen–Shannon divergence use natural
  logs. Max absolute error, RMSE, and cosine use raw logits. Cosine is 1 for
  two zero rows and 0 for one zero row. Ties favor lower IDs. Top-5 overlap is
  the intersection size divided by `min(5, vocab_size)`.
- Exact JS needs both normalizers. Each row has one streaming normalization
  pass, then all eight metrics share one pass using stack top-5 buffers.
  To read each source only once, pass a disjoint span of at least `2*n` floats
  to `compare_logit_distributions(ref, cand, n, Backend::Auto, scratch)`.
  Normalization saves the rows there for the metrics pass.

See the [public header](include/simd_softmax_cross_entropy.hpp) for backend
selection and argument order.

## Measured throughput

AMD Ryzen 7 5800X, Linux, GCC 13.3, `-O3`, one thread. Each token is one
vocabulary row for NLL or a pair for comparison. The benchmark reuses seeded
rows in [-8, 8] with candidates rounded to eighths, without scratch. Values
are medians of seven timed samples after warmup. Timings vary with hardware
and workload.

| Kernel | Vocab | Scalar tokens/s | Scalar µs/token | AVX2+FMA tokens/s | AVX2+FMA µs/token |
|---|---:|---:|---:|---:|---:|
| NLL | 32,768 | 6,605.10 | 151.40 | 30,417.97 | 32.88 |
| Comparison | 32,768 | 954.05 | 1,048.17 | 5,175.62 | 193.21 |
| NLL | 131,072 | 1,633.77 | 612.08 | 7,534.98 | 132.71 |
| Comparison | 131,072 | 235.96 | 4,238.06 | 1,292.97 | 773.41 |
