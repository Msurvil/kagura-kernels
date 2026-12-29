# avx-nvfp4-gemv

A standalone MIT-licensed C++20 library for NVFP4 quantization, dequantization,
FP32 dot products and small-batch GEMV. No external dependencies. All kernels
use caller-owned storage and allocate no heap memory on valid calls.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. Only the AVX2 translation unit gets
`-mavx2 -mfma` or MSVC `/arch:AVX2`. Runtime dispatch checks CPU and OS support.
Set `-DNVFP4_ENABLE_AVX2=OFF` for a scalar-only build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_nvfp4
./build-release/bench_nvfp4 --scalar
```

With Visual Studio, run the benchmark from `build-release/Release`. For a
separate sanitizer build on Linux with GCC or Clang, run

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DNVFP4_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## API and layout

Use `add_subdirectory(avx-nvfp4-gemv)` and link `nvfp4::nvfp4`. The
[public header](include/nvfp4/nvfp4.hpp) exposes all four operations.
The optional last argument selects `Backend::Auto` (default), `Scalar` or
`AVX2`. An unavailable AVX2 backend falls back to scalar.

```cpp
#include <nvfp4/nvfp4.hpp>
#include <array>
#include <cmath>

int main() {
    std::array<float, 32> w{6.f};
    w[16] = -3.f;
    std::array<nvfp4::BlockNVFP4, 2> blocks{};
    float g = nvfp4::quantize_fp32_to_nvfp4(w, blocks);
    nvfp4::MatrixViewNVFP4 matrix{blocks, 2, 16, g};
    std::array<float, 16> x{1.f};
    std::array<float, 2> y{};
    nvfp4::gemv_nvfp4_fp32(matrix, x, y, 1);
    return std::abs(y[0] - 6.f) < 1e-5f && std::abs(y[1] + 3.f) < 1e-5f ? 0 : 1;
}
```

- Each 9-byte block holds one nonnegative OCP E4M3fn scale (codes 0–126)
  and eight bytes of E2M1 pairs, even index in the low nibble. The FP32
  tensor scale is stored separately. Decode with `w = (global * local) * q`.
- The quantizer maximizes range use by mapping the tensor absolute peak to
  `448 × 6`. The global scale is `peak / 2688` with FP32 range guards, or 1
  for all-zero input. Each nonzero block rounds `block_peak / (6 * global)`
  to a positive E4M3fn scale, keeping the product representable. Elements
  round to the nearest E2M1 value. Use default IEEE rounding (ties to even)
  with subnormals enabled. Extreme outliers can round small weights to zero.
- Dense row-major GEMV computes `Y[M,N] = X[M,K] × W[N,K]ᵀ` for M from 1
  through 16, positive N and K, and K divisible by 16. The AVX2 kernel shares
  each weight decode across up to four vectors with two FMA chains per vector.
  Buffers must be disjoint and exactly sized. Invalid shapes, invalid global
  scales and nonfinite quantizer inputs throw `std::invalid_argument`.

## Measurements

AMD Ryzen 7 5800X, Linux, GCC 13.3 `-O3`, one thread. Median of seven runs
after two warmups. Effective GB/s counts FP32 plus packed bytes once for
conversion and packed weight bytes once per GEMV, independent of M. These
rates include all passes and can reflect cache reuse.

| Rows × columns | Backend | Quantize | Dequantize | GEMV M=1 | M=4 | M=8 | M=16 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4096 × 4096 | AVX2+FMA | 6.61 | 22.83 | 4.74 | 3.67 | 1.81 | 0.89 |
| 4096 × 4096 | Scalar | 1.19 | 15.14 | 0.26 | 0.07 | 0.04 | 0.02 |
| 5120 × 2304 | AVX2+FMA | 6.67 | 25.24 | 4.73 | 3.58 | 1.76 | 0.87 |
| 5120 × 2304 | Scalar | 1.38 | 16.82 | 0.30 | 0.08 | 0.04 | 0.02 |

On 4,096 deterministic blocks with varying amplitudes, relative RMS error
was 10.19% for NVFP4 and 10.12% for FP4 with an FP32 scale per block.
With tensor amplitude `1e6`, FP4 using only an E4M3fn block scale reached
99.40% error. Run `./build-release/test_nvfp4 accuracy` for all three ranges.
