# avx-iq4nl-gemv

MIT-licensed C++20 static library for single-threaded IQ4_NL × Q8_0 GEMV and
small-batch GEMM. The kernels and quantizers use no heap allocations or
third-party dependencies.

## Build and test

Use CMake 3.21+ and a C++20 compiler. GCC, Clang and MSVC have separate
per-source SIMD flags. CMake probes the intrinsics before enabling each kernel.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_iq4nl
```

With Visual Studio, run `build/Release/bench_iq4nl.exe`. For a separate
ASan + UBSan build on Linux, use GCC or Clang.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ4NL_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

## Use

Add the project with `add_subdirectory` and link `iq4nl::iq4nl`. The example
computes two outputs for one input vector.

```cpp
#include <iq4nl/iq4nl.hpp>

int main() {
    float weights[64]{1.0f}, input[32]{2.0f}, output[2];
    iq4nl::BlockIQ4NL blocks[2];
    iq4nl::BlockQ8_0 scratch[1];
    if (!iq4nl::quantize_iq4nl(weights, blocks)) return 1;
    const iq4nl::MatrixViewIQ4NL w{blocks, 2, 32};
    return iq4nl::gemv(w, input, output, scratch) ? 0 : 1;
}
```

- `gemm(w, x, m, y, scratch)` computes **Y = X Wᵀ**. All buffers are contiguous,
  row-major and disjoint. For W of shape N × K, X is M × K and Y is M × N.
  K must be a multiple of 32 and M must be 1–16. The view borrows N × (K/32) blocks.
- Supply M × (K/32) Q8_0 scratch blocks for FP32 inputs. To reuse activations,
  call `quantize_q8_0` once and pass the blocks to `gemm(w, q8, m, y)`.
  `gemm_reference` dequantizes weights and computes FP32 dots with FP32 inputs.
- Each 18-byte IQ4_NL block stores a binary16 scale and 16 packed bytes. Byte
  `i` selects LUT entries for weights `i` (low nibble) and `i+16` (high).
  The encoder fits a signed scale and picks the nearest LUT entry after rounding
  the scale to binary16. Q8_0 uses a binary16 scale and 32 signed bytes.
- Calls return `false` for invalid shapes, insufficient capacity, unsupported
  backends or nonfinite quantizer input. Quantization may write earlier blocks
  before encountering a nonfinite value.
- `Backend::Auto` checks CPUID and OS vector state, preferring AVX-VNNI, then
  AVX2, then scalar. Check `available(backend)` before forcing a backend.
  SIMD tiles cache up to 4 KiB of activation scales on the stack. Wider rows
  use inline conversion.

## Measured results

AMD Ryzen 7 5800X, GCC 13.3, Linux, Release `-O3`, AVX2. Each cell gives
**ms / GB/s** for a full batch, using the median of nine warmed samples.
Effective GB/s counts the compressed weight matrix once per batch
(`N × K × 18/32` bytes). Timing excludes quantization and allocation.

| N × K | M = 1 | M = 4 | M = 8 | M = 16 |
|---|---:|---:|---:|---:|
| 4096 × 4096 | 0.791 / 11.930 | 1.660 / 5.683 | 3.321 / 2.842 | 6.644 / 1.420 |
| 5120 × 2304 | 0.619 / 10.721 | 1.237 / 5.363 | 2.368 / 2.802 | 4.721 / 1.406 |

`bench_iq4nl` accepts `auto`, `scalar`, `avx2` or `avx-vnni`. This host
lacked AVX-VNNI. The VNNI object compiled and the parity suite skips that
backend on unsupported CPUs.

On 2,048 seeded Gaussian blocks, the test measured mean squared error of
0.00566543 for IQ4_NL and 0.00731666 for linear Q4_0. Results depend on the
input distribution.
