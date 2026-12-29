# simd-gelu-silu-act

MIT-licensed C++20 activation kernels for contiguous FP32 and BF16 tensors.
No external dependencies, allocations, alignment requirements or padding.

## Build and use

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_activations
```

Use CMake 3.21+ with GCC, Clang or MSVC. Multi-config generators put executables
under the configuration directory. To embed, use `add_subdirectory` and link
`simd_act::simd_act`.

```cpp
#include <simd_act.hpp>

void example(float* gate, const float* up, float* out, std::size_t n) {
    simd_act::swiglu(gate, up, out, n);
    simd_act::gelu_erf(gate, n);  // in place
    simd_act::silu(gate, out, n, simd_act::Backend::Scalar);
}
```

- Unary functions are `silu`, `gelu_erf`, `gelu_tanh`, `quick_gelu` and
  `relu_squared`. QuickGELU uses `x * sigmoid(1.702*x)`. The tanh GeLU
  argument is `sqrt(2/pi) * (x + 0.044715*x^3)`.
- `swiglu`, `geglu_erf` and `geglu_tanh` compute `activation(gate) * up`
  in one pass. Append `_interleaved` and pass `(pairs, out, n)` for
  `[gate0, up0, gate1, up1, ...]`. In every call, `n` counts outputs.
  Output may start at an input's address. Avoid other overlaps.
- Use either `float` or `simd_act::bf16` throughout a call. BF16 supports
  explicit conversion to/from float, `bf16::from_bits(raw)` and `.bits`.
  Fused kernels multiply the FP32 activation by FP32 up before the single
  BF16 round-to-nearest-even store. An activation that underflows to zero
  stays zero even if a large multiplier would have rescued the FP64 product.
- The optional final argument is `Backend::Auto` (default), `Scalar` or
  `AVX2`. `resolve()` reports the selected backend. AVX2 requires CPUID
  support for AVX2 and FMA plus OS support for YMM state. Requests fall
  back to scalar when unavailable. Use `-DSIMD_ACT_ENABLE_AVX2=OFF` to
  build only the portable backend.

## Accuracy

Scalar uses FP64 math rounded to FP32. AVX2 uses eight FP32 lanes, compensated
exponent reduction and degree 7 and 12 minimax polynomials for the exponential
and scaled Gaussian tail. [tools/fit.cpp](tools/fit.cpp) reproduces the fits.
Negative tails use complementary formulas to avoid cancellation. Smooth
activations map negative infinity to negative zero. ReLU² maps nonpositive
inputs to positive zero. NaNs propagate. Use IEEE round-to-nearest with
gradual underflow and leave fast-math disabled.

The optional `./build/test_activations exhaustive` checked all 2³² FP32 bit
patterns per unary kernel on the AVX2 machine below (187 s). ULP measures
distance to the FP32-rounded FP64 reference. Absolute maxima cover
`[-20, 20]`, relative maxima cover normal-range nonzero references with finite
FP32 outputs. Subnormals use ULP, and the tests check zero signs, infinities
and NaN classification separately. Decimal bounds below round up.

| AVX2 unary | Max absolute | Max relative | Max ULP |
|---|---:|---:|---:|
| SiLU | 9.537e-7 | 2.264e-7 | 3 |
| GeLU-erf | 2.385e-7 | 3.933e-7 | 6 |
| GeLU-tanh | 2.385e-7 | 2.302e-7 | 3 |
| QuickGELU | 4.769e-7 | 2.235e-7 | 3 |
| ReLU² | 1.526e-5 | 5.960e-8 | 0 |

CTest checks 1,543,699 FP32 inputs per operation, including a 1/32768 grid
on `[-20, 20]`, tails, extremes and subnormals. References use FP64
`erf`, `tanh` and `exp` with `erfc` or equivalent exponentials in the left
tail. Scalar unary results matched the rounded reference on this sweep.
With up values from −255/128 to 255/128, the largest fused errors were
3.796e-6 absolute, 3.529e-7 relative and 5 ULP. These gated measurements
apply to the sampled pairs. The BF16 sweep covers all 65,536 gate encodings
and observed 0 BF16 ULP unary and at most 1 gated against the reference
rounded via FP32. Layout tests cover aliasing, unaligned pointers and tails.

## Benchmark

GCC 13.3, Linux x86-64, Ryzen 7 5800X, Release `-O3`, one thread. Each cell
gives **µs per call / effective GB/s** at 262,144 outputs. The CSV benchmark
also runs 2,048, 8,192 and 32,768 outputs, all unary functions and both gated
layouts. It reports the median of seven warmed batches.

| Type | Kernel | Scalar unfused | Scalar fused | AVX2 unfused | AVX2 fused |
|---|---|---:|---:|---:|---:|
| FP32 | SwiGLU | 2325.56 / 2.25 | 2298.64 / 1.37 | 151.52 / 34.60 | 127.38 / 24.70 |
| FP32 | GeGLU-erf | 5723.34 / 0.92 | 5684.38 / 0.55 | 238.16 / 22.02 | 217.02 / 14.49 |
| FP32 | GeGLU-tanh | 2436.04 / 2.15 | 2449.69 / 1.28 | 202.24 / 25.92 | 179.41 / 17.53 |
| BF16 | SwiGLU | 2595.65 / 1.01 | 2481.63 / 0.63 | 233.56 / 11.22 | 205.35 / 7.66 |
| BF16 | GeGLU-erf | 6018.00 / 0.44 | 6000.98 / 0.26 | 297.33 / 8.82 | 278.20 / 5.65 |
| BF16 | GeGLU-tanh | 2695.65 / 0.97 | 2633.80 / 0.60 | 281.75 / 9.30 | 252.99 / 6.22 |

Effective bandwidth counts 2 element transfers for unary, 3 for fused and
5 for unfused, including writing and reading a temporary of the tensor type.
Fusion can reduce both latency and reported GB/s. The BF16 temporary also
introduces an extra rounding step.

### ASan and UBSan on Linux

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```
