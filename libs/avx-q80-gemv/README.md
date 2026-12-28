# avx-q80-gemv

MIT-licensed C++20 static library for single-threaded Q8_0 GEMV and small-batch
GEMM. It has no third-party dependencies. All kernels use caller-owned buffers
and fixed-size stack storage with no heap allocations.

## Build and test

Use CMake 3.20+ and a C++20 compiler. GCC and Clang use `-O3` in Release.
With a multi-config generator such as Visual Studio, add `--config Release`
to the build and `-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_q80_gemv

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQ80_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

The combined ASan/UBSan option requires GCC or Clang. Use
`-DQ80_ENABLE_SIMD=OFF` for a scalar-only build. CTest skips unavailable
ISAs. On Linux it also checks the archive for allocator references with `nm`.

## API

Use `add_subdirectory(avx-q80-gemv)` and link `q80::gemv`. The example computes
two output rows of five floats each. Set the batch size to one for GEMV.

```cpp
#include <avx_q80_gemv.hpp>

bool example(const float* weights, const float* inputs, float* output) {
    constexpr std::size_t rows = 5, k = 64, m = 2, stride = k / q80::QK8_0;
    q80::BlockQ8_0 w[rows * stride], x[m * stride];
    return q80::quantize_q8_0(weights, rows * k, w) &&
           q80::quantize_q8_0(inputs, m * k, x) &&
           q80::gemm_q8_0_f32({w, rows, k, stride}, {x, m, k, stride}, output, rows);
}
```

- `Y = X Wᵀ` with W shaped `rows × K`, X shaped `M × K` and Y shaped `M × rows`.
  M is 1–16 and K is divisible by 32. Input row strides count blocks, output
  stride counts floats. Padding is allowed. Keep outputs disjoint from inputs.
- Each 34-byte block holds a native-endian binary16 scale followed by 32 signed
  bytes. Quantization uses peak magnitude divided by 127, rounds codes halfway
  away from zero and stores the scale rounded to nearest even. A zero block
  stays zero. Nonzero scales have a floor of 2⁻²⁴. Nonfinite inputs and
  magnitudes above 65504 × 127 return false. Discard output on failure.
- `dequantize_q8_0` expands to FP32. Both conversion functions count floats.
  `dot_block_q8_0` returns an exact unscaled integer sum for one block.
  `dot_q8_0_q8_0` takes a block count and returns a scaled FP32 sum.
- `resolve()` checks CPUID and OS vector support, preferring AVX-VNNI, then
  AVX2, then Scalar. The VNNI translation unit requires compiler support.
  Check `available(backend)` before forcing a backend. An unavailable explicit
  selection falls back to Scalar.

The SIMD kernels split each 4 × M tile into register groups of four rows and
one or two batch columns. Each pair shares weight loads. Larger batches revisit
64-block panels in cache. The kernels reduce each output once after all K blocks.
If activations contain −128, the kernels split each weight into low bits minus
its sign bit to avoid byte negation overflow. Scalar and SIMD use the same FP32
reduction order. Keep fast-math disabled for bitwise parity.

## Measured performance

AMD Ryzen 7 5800X virtualized host, AVX2, GCC 13.3, Release, one thread.
Each entry is the median of nine warmed samples with quantization excluded.
GB/s counts the compressed weights once per call and GFLOP/s counts
`2 × rows × K × M` equivalent operations. These are effective rates for reused
data. Hardware cache behavior and VM scheduling affect the results.

| Weights | M | ms | GB/s | GFLOP/s |
|---|---:|---:|---:|---:|
| 4096 × 4096 | 1 | 0.561 | 31.79 | 59.84 |
| 4096 × 4096 | 4 | 1.785 | 9.99 | 75.21 |
| 4096 × 4096 | 8 | 3.527 | 5.05 | 76.10 |
| 4096 × 4096 | 16 | 7.184 | 2.48 | 74.73 |
| 5120 × 2304 | 1 | 0.405 | 30.92 | 58.21 |
| 5120 × 2304 | 4 | 1.268 | 9.89 | 74.45 |
| 5120 × 2304 | 8 | 2.486 | 5.04 | 75.92 |
| 5120 × 2304 | 16 | 4.931 | 2.54 | 76.55 |

GCC 13.3 and Clang 18.1 built both SIMD paths. This host lacks AVX-VNNI,
so the VNNI instructions were verified by disassembly only. MSVC was untested.
