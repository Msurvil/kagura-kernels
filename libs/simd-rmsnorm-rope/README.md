# simd-rmsnorm-rope

MIT-licensed C++20 static library for RMSNorm, residual addition, RoPE, and
fused per-head QK normalization and rotation. All buffers belong to the caller.
The kernels and table generator use no heap storage or external dependencies.

## Build and verify

Use CMake 3.20+ with GCC, Clang, or MSVC. On multi-config generators, build
with `--config Release` and run CTest with `-C Release`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/bench_rmsnorm_rope

# ASan and UBSan with GCC or Clang
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DSRR_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san --output-on-failure
```

Use `-DSRR_ENABLE_AVX2=OFF` for a scalar-only build. Otherwise only the SIMD
translation unit targets AVX2. `Backend::Auto` checks CPUID and OS support for
XMM/YMM state, then selects AVX2 with FMA when available. FP16 also requires
F16C. Use `best_backend<T>()` to query selection or pass `Backend::Scalar` or
`Backend::AVX2` explicitly. An unavailable request returns `Status::UnsupportedBackend`.

## Use

Add `add_subdirectory(simd-rmsnorm-rope)` and link your target with
`simd_rmsnorm_rope::simd_rmsnorm_rope`. See the [public API](include/simd_rmsnorm_rope.hpp).

```cpp
#include <simd_rmsnorm_rope.hpp>
#include <array>

int main() {
    namespace srr = simd_rmsnorm_rope;
    std::array<float, 2 * 4 * 128> q{};
    std::array<float, 128> weight;
    weight.fill(1.0f);
    float c[16 * 32], s[16 * 32];
    const std::int32_t positions[]{7, 3};
    srr::RopeConfig config{srr::Scaling::YaRN, 10000, 4, 4096, 32, 1, 1.1f};
    if (srr::rope_precompute_tables(c, s, 16, 64, config) != srr::Status::Ok) return 1;
    auto status = srr::rmsnorm_rope_fused(q.data(), weight.data(), q.data(),
        {2, 4, 128}, positions, {c, s, 16, 64}, srr::Layout::NeoX);
    return status == srr::Status::Ok ? 0 : 1;
}
```

- Use contiguous `float`, `fp16`, or `bf16` buffers of the same type, including
  weights. Arithmetic and reductions use FP32. Both 16-bit formats round to
  nearest, ties to even. Input and output may be identical. Other buffers must
  be disjoint. No SIMD alignment or padding is required.
- `rmsnorm` treats each row independently and computes
  `x / sqrt(mean(x²) + eps) * weight` with a shared weight vector. Dimensions
  and finite epsilon must be positive. `rmsnorm_residual` adds in FP32, stores
  the sum back in the residual format and normalizes that stored value.
- `rope_apply` uses contiguous `[tokens, heads, head_dim]` and checks every
  position before writing. Each FP32 table has shape `[n_positions, rotary_dim/2]`.
  The rotary prefix is even and no longer than a head. GPT-J pairs neighbors.
  NeoX pairs the two halves of the prefix. The suffix is preserved. Passing
  empty tables with `rotary_dim = 0` skips rotation.
- `rmsnorm_rope_fused` normalizes the entire head with shared `weight[head_dim]`
  and rotates the prefix before rounding the output. Call it for Q and K
  separately. Up to 256 elements per head, a reusable 1 KiB stack buffer
  allows one input read. Larger heads reread the input after reduction.
  Neither path writes a normalized intermediate tensor.

## Frequencies

For pair `i` in rotary width `d`, standard frequency is `theta_base^(-2i/d)`.
Static NTK multiplies the base by `scale_factor^(d/(d-2))` for `d > 2`.
YaRN linearly blends standard and divided-by-scale frequencies from
`floor(b(beta_fast))` to `ceil(b(beta_slow))`, clamping the blend to [0, 1].
Here `b(beta) = d * log(original_context_length / (2π beta)) / (2 log(theta_base))`.
YaRN multiplies both tables by the explicit amplitude `mscale` (default 1).
Use `theta_base > 1`, `scale_factor >= 1`, and `beta_fast > beta_slow > 0`.

## Measured performance

AMD Ryzen 7 5800X VM, GCC 13.3, `-O3`, one thread, AVX2. Each cell shows
**µs per call / effective GB/s** for the median of seven warm batches.
M is the token count, with 4096 features or 32 heads of width 128 and
full rotation. Bandwidth counts input and output bytes, plus the residual
read and write when applicable. It excludes weights, tables, and repeated
reads. Cache reuse affects the results.

| Format | M | RMSNorm | Residual + RMSNorm | NeoX RoPE | NeoX fused | GPT-J RoPE | GPT-J fused |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 0.422 / 77.59 | 0.789 / 83.04 | 0.343 / 95.57 | 0.802 / 40.84 | 0.407 / 80.51 | 0.982 / 33.38 |
| FP16 | 1 | 0.343 / 47.82 | 0.550 / 59.62 | 0.241 / 67.96 | 0.861 / 19.03 | 0.440 / 37.27 | 1.078 / 15.20 |
| BF16 | 1 | 0.771 / 21.26 | 1.463 / 22.40 | 0.583 / 28.08 | 1.315 / 12.46 | 0.816 / 20.09 | 1.558 / 10.52 |
| FP32 | 8 | 3.154 / 83.11 | 5.079 / 103.23 | 2.900 / 90.38 | 6.252 / 41.93 | 3.104 / 84.45 | 8.035 / 32.63 |
| FP16 | 8 | 2.702 / 48.51 | 4.497 / 58.29 | 2.104 / 62.29 | 6.645 / 19.73 | 3.458 / 37.90 | 8.382 / 15.64 |
| BF16 | 8 | 6.152 / 21.30 | 11.870 / 22.09 | 4.588 / 28.57 | 10.328 / 12.69 | 6.467 / 20.27 | 12.195 / 10.75 |
| FP32 | 64 | 28.760 / 72.92 | 42.276 / 99.21 | 23.646 / 88.69 | 50.995 / 41.13 | 25.338 / 82.77 | 65.140 / 32.19 |
| FP16 | 64 | 22.189 / 47.26 | 36.941 / 56.77 | 17.249 / 60.79 | 53.968 / 19.43 | 28.150 / 37.25 | 67.687 / 15.49 |
| BF16 | 64 | 49.798 / 21.06 | 95.036 / 22.07 | 37.343 / 28.08 | 83.340 / 12.58 | 52.679 / 19.90 | 98.170 / 10.68 |

Run `bench_rmsnorm_rope --scalar` to measure the scalar backend.
