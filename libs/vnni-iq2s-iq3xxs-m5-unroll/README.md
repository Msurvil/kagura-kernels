# vnni-iq2s-iq3xxs-m5-unroll

A zero-dependency C++20 static library for multiplying a packed IQ2_S or IQ3_XXS
matrix by **M independent pre-quantized Q8_K vectors**. The default kernel
computes two rows for five vectors. Widths 1 through 8 have separate compile-time
unrolls. The caller owns all storage.

## Build and test

Use CMake 3.21+ and a C++20 compiler. The commands use the workspace's
`oss-build-slot` semaphore. Omit that prefix on machines without the wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/iq_bench 256 5 5 auto
```

For ASan and UBSan, configure a separate Debug build with
`-DVNNI_IQ_SANITIZE=ON` on GCC or Clang. For Visual Studio 2022 (MSVC 19.44),
use x64, `--config Release` for the build and `-C Release` for CTest.
To embed, use `add_subdirectory` and link `vnni_iq::vnni_iq`.

## API

```cpp
#include <vnni_iq/gemv.hpp>

vnni_iq::status evaluate(std::span<const vnni_iq::iq2_s> weights,
                         std::span<const vnni_iq::q8_k> x,
                         std::span<float> y) {
    return vnni_iq::gemv(weights, x, y);  // M = 5, two rows, automatic ISA
}
```

An overload takes `iq3_xxs` weights. An optional fourth argument such as
`vnni_iq::options{3, vnni_iq::row_tile::one, vnni_iq::backend::avx2}` sets
width, tile and backend. For `B = K / 256` whole blocks, pass exact contiguous
spans in the following order.

| Buffer | Logical shape | Element size |
| --- | --- | --- |
| Weights | `[rows][B]` | IQ2_S 82 bytes or IQ3_XXS 98 bytes |
| Activations | `[M][B]` | Q8_K 292 bytes, including 16 unused block sums |
| Output | `[M][rows]` | FP32, overwritten |

Only natural alignment is required. Output must be disjoint from both inputs.
Use finite scales. Weight `d` holds binary16 bits and activation `d` is FP32.
The structures match little-endian ggml blocks on x86. Zero rows are valid,
zero blocks produce zeros, and an odd final row uses the single-row kernel.
Invalid shapes, invalid options and unsupported backends return an error
without modifying output.

## Kernels and correctness

`best_backend()` chooses AVX-VNNI, AVX2 or scalar. Both SIMD paths require
FMA and OS-enabled YMM state. AVX-VNNI also requires CPUID leaf 7, subleaf 1,
EAX bit 4. Separate translation units keep dispatch portable. Non-x86 builds
and `-DVNNI_IQ_SIMD=OFF` use scalar code.

The SIMD kernels decode 32 weights at a time using 32-byte-aligned constant
tables. Both rows reuse each activation load and share a YMM accumulator per
vector. Unsigned activation magnitudes preserve `-128`. Four products fit in
signed 16 bits even at `4 × 128 × 62 = 31744`. The VEX path uses
`VPDPBUSD` and `VPDPWSSD`. Both paths apply odd integer group scales before
converting block sums to FP32. FMA accumulates across blocks, with a single
horizontal reduction per output at the end. Summation order can change low bits.

The 11 tests include fixed ggml answers, every codebook entry, every binary16
encoding, signed extremes, shape errors, odd rows and an allocation audit.
On deterministic 65-row, K=8192 inputs over M=1…8, minimum per-vector cosine
exceeded 0.99999999999998 against FP64 decoding of the same Q8_K data.
Against the original synthetic FP32 activations, minima were **0.99998943**
for IQ2_S and **0.99998981** for IQ3_XXS. Both checks require at least 0.9995.

## Cold-weight throughput

`iq_bench [MiB] [repetitions] [M] [auto|scalar|avx2|vnni]` reports decimal
GB/s of packed weights read once per call, independent of M. It alternates
tile order, compares outputs and divides weight bytes by median elapsed time.
On x86-64 with CLFLUSH it flushes every weight line and fences before timing.
Elsewhere, choose a streaming matrix larger than the last-level cache.

Measured on a Ryzen 7 5800X KVM guest, Linux, GCC 13.3 Release, one thread
pinned to CPU 1, native AVX2/FMA, K=8192, 256 MiB per format, five timed
passes per tile after warm-up. Each pass started with cold weights. These
are effective kernel rates, including unpacking and arithmetic.

| Format | M | 1 row GB/s | 2 rows GB/s | 2 rows / 1 row |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S | 1 | 3.777 | 3.398 | 0.899× |
| IQ3_XXS | 1 | 4.407 | 4.026 | 0.914× |
| IQ2_S | **5** | 2.158 | 2.201 | 1.020× |
| IQ3_XXS | **5** | 2.689 | 2.750 | 1.023× |
| IQ2_S | 8 | 1.564 | 2.046 | 1.308× |
| IQ3_XXS | 8 | 1.756 | 2.299 | 1.309× |

On this host a single row was faster for M=1. The host lacked AVX-VNNI,
so Intel SDE Alder Lake emulation was used for VNNI correctness checks only.

## License

[MIT](LICENSE). [NOTICE](NOTICE) records the ggml codebook revision and license.
