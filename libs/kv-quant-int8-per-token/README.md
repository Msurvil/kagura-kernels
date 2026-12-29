# kv-quant-int8-per-token

A standalone MIT-licensed C++20 library for CPU KV caches. Each K or V vector
gets its own parameters per token and head. All kernels use caller-owned
buffers and allocate no heap memory. Supported head dimensions are 64, 128,
192 and 256.

## Build and test

Use CMake 3.21+ and a C++20 compiler. There are no third-party dependencies.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_kv_int8

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DKV_INT8_SANITIZE=ON
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j1 --output-on-failure
```

For Visual Studio use `--config Release` on the build and `-C Release` on
CTest. The combined sanitizer option requires GCC or Clang. Set
`-DKV_INT8_SIMD=OFF` for a scalar-only build. To embed, use
`add_subdirectory(kv-quant-int8-per-token)` and link the `kv_int8` target.

## One head

Store the tokens of each head contiguously, in separate K and V arrays.

```cpp
#include <kv_int8.hpp>

void decode(const float* query, const float k[2][128], const float v[2][128],
            float* out) {
    using namespace kv_int8;
    Sym<128> keys[2], values[2];
    for (int t = 0; t < 2; ++t) {
        pack_kv_int8_sym(k[t], keys[t]);
        pack_kv_int8_sym(v[t], values[t]);
    }
    attention_decode_i8(query, keys, values, 2, out);
}
```

| Record | Codes | Reconstruction | Bytes |
|---|---|---|---|
| `Sym<D>` | signed −127…127 | `q * scale` | D + 4 |
| `Asym<D>` | unsigned 0…255 | `q * scale + zero_point` | D + 8 |

Symmetric scale is `max(abs(x)) / 127`. Asymmetric scale is
`(max(x) - min(x)) / 255` with `zero_point = min(x)`. Zero ranges use
scale 1 and zero codes. Use finite inputs, the default round-to-nearest
mode and magnitudes that keep FP32 intermediate sums and products finite.
Float buffers hold D elements and must not overlap outputs. No special SIMD
alignment is required.

- `pack_kv_int8_sym`, `unpack_kv_int8_sym` and `dot_q_f32_k_i8_sym` have
  matching `_asym` variants. Dots consume packed keys directly.
- `accum_v_i8(out, weight, value)` adds the weighted vector to `out`.
- `attention_decode_i8` overwrites `out` with online softmax attention in one
  pass, returning zeros for an empty sequence. Its optional score multiplier
  defaults to `1/sqrt(D)`. No sequence-length scratch space is needed.
- `dot_q_i8_k_i8_sym` accepts an explicitly packed symmetric query and key.
  Only this integer dot uses the optional AVX-VNNI translation unit.

The last optional argument selects `Backend::Auto`, `Scalar`, `AVX2` or
`AVXVNNI`. CPUID and OS vector-state checks gate AVX2 + FMA and AVX-VNNI.
Unsupported requests fall back to `best_backend()`. Check `is_supported(backend)`
before requiring a specific backend. Decode dispatches once per sequence.

## Measurements

Ryzen 7 5800X VM, GCC 13.3 `-O3`, one thread, D=128, AVX2/FMA with F16C
for FP16. Each result is the median of seven warmed batches. Speedup is
baseline time divided by INT8 time. Values above 1 favor INT8.

| Tokens | Kernel | Sym GB/s | ×FP32 | ×FP16 | Asym GB/s | ×FP32 | ×FP16 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | pack | 42.16 | 0.60 | 0.43 | 35.52 | 0.50 | 0.36 |
| 1024 | K-dot | 22.31 | 1.10 | 0.87 | 18.24 | 0.87 | 0.69 |
| 1024 | V-accum | 20.44 | 1.10 | 0.97 | 20.61 | 1.08 | 0.95 |
| 1024 | decode | 13.94 | 1.05 | 0.95 | 13.71 | 1.00 | 0.91 |
| 8192 | pack | 36.48 | 0.55 | 0.40 | 34.35 | 0.51 | 0.38 |
| 8192 | K-dot | 21.13 | 1.02 | 0.83 | 17.67 | 0.83 | 0.68 |
| 8192 | V-accum | 19.62 | 1.02 | 0.96 | 19.87 | 1.00 | 0.95 |
| 8192 | decode | 13.63 | 1.03 | 0.94 | 13.50 | 0.99 | 0.90 |
| 32768 | pack | 29.87 | 1.08 | 0.51 | 31.71 | 1.14 | 0.54 |
| 32768 | K-dot | 21.63 | 1.13 | 0.83 | 17.64 | 0.89 | 0.66 |
| 32768 | V-accum | 20.13 | 1.10 | 0.97 | 19.91 | 1.06 | 0.93 |
| 32768 | decode | 13.77 | 1.29 | 0.94 | 12.93 | 1.18 | 0.86 |

Bandwidth counts logical bytes including metadata. Pack counts FP32 reads
and destination writes, K-dot and V-accum count one row per token, and
decode counts both K and V. Query and output reuse is excluded. FP32 pack
copies rows. FP16 pack converts them. All formats use the same online
softmax with FP32 accumulation. Cache residency and CPU load affect results.

At 32,768 tokens decode took 812 µs for FP32, 591 µs for FP16, 628 µs for
symmetric INT8 and 690 µs for asymmetric INT8. The lowest CTest cosine
against an independent FP32 KV reference was 0.99993889. GCC Release,
scalar-only and Clang 18 ASan + UBSan tests passed with zero observed
hot-path allocations. MSVC and native AVX-VNNI execution were untested here.
