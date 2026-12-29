# kv-int4-group-pack

MIT-licensed C++20 static library for per-group INT4 KV caches. No external
dependencies. All kernels use caller-owned buffers, allocate no heap memory,
and accept naturally aligned data. The fused kernels decode directly into
the query dot product or weighted output update.

## Use

Add this directory with CMake's `add_subdirectory` and link `kv_int4::kv_int4`.
The public header is [kv_int4.hpp](include/kv_int4.hpp).

```cpp
#include "kv_int4.hpp"
using namespace kv_int4;

// One key and value per token. The caller supplies the attention weight.
constexpr std::size_t D = 128;
float key[D]{}, value[D]{}, query[D]{}, out[D]{};
BlockKVQ4Asym k[D / group_size];
BlockKVQ4Sym v[D / group_size];

int main() {
    query[0] = 1.0f;
    key[0] = 15.0f;
    value[0] = 7.0f;
    pack_fp32_to_kv_q4_asym(key, k, D);
    pack_fp32_to_kv_q4_sym(value, v, D);
    const float score = dot_fp32_kv_q4_asym(query, k, D);
    weighted_accum_kv_q4(out, 1.0f, v, D);  // out += weight * decode(v)
    return score == 15.0f && out[0] == 7.0f ? 0 : 1;
}
```

Each function takes the number of FP32 elements. Use non-overlapping buffers
and a multiple of 32. Zero or incomplete dimensions leave outputs untouched
and return zero for dots. Pass an optional final `Backend::Scalar` or
`Backend::AVX2` argument. The default `Backend::Auto` uses AVX2 with FMA when
CPUID and the OS support it. Unavailable requests fall back to Scalar.
`resolve_backend()` reports the selection. FMA and reduction order can change
the last bits of scores and weighted sums.

## Format

Each group has 32 samples. Metadata uses native-endian IEEE binary16 bits.
In `qs[i]`, the low nibble holds sample `2*i` and the high nibble holds `2*i+1`.

| Block | Bytes | Metadata | Initial scale | Decode nibble n |
|---|---:|---|---|---|
| `BlockKVQ4Asym` | 20 | scale, zero_min = min | (max − min) / 15 | n × scale + zero_min |
| `BlockKVQ4Sym` | 18 | scale | max(max / 7, −min / 8) | (n − 8) × scale |

Packing maps NaNs to zero and clamps to ±65504, including infinities. It
rounds metadata to FP16, floors positive scales at 2⁻²⁴, then quantizes with
the stored coefficients and the default nearest-even FP rounding mode.
A zero scale encodes a constant asymmetric block or an all-zero symmetric block.

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC. Only the SIMD translation unit
receives AVX2 flags. Set `-DKV_INT4_ENABLE_AVX2=OFF` for a scalar-only build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release -j2 --output-on-failure
./build/bench_kv_int4

# Separate GCC or Clang sanitizer build
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DKV_INT4_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

For Visual Studio generators, run `build/Release/bench_kv_int4.exe`.

## Measured performance

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, Release `-O3`, one thread, D = 128.
Each cell gives **ns/token / GB/s**. The benchmark takes the median of seven
warmed batches with one call per token. Effective bandwidth counts FP32 plus
packed bytes for pack/unpack and only streamed KV bytes for fused operations.
The query and output are reused across tokens. Cache residency affects results.

| Backend | Format | Tokens | Pack | Unpack | K-dot | V-accum |
|---|---|---:|---:|---:|---:|---:|
| Scalar | asym | 1024 | 514.36 / 1.15 | 66.54 / 8.90 | 103.12 / 0.78 | 27.18 / 2.94 |
| Scalar | sym | 1024 | 492.37 / 1.19 | 18.58 / 31.44 | 81.30 / 0.89 | 29.16 / 2.47 |
| Scalar | asym | 8192 | 411.18 / 1.44 | 53.36 / 11.09 | 82.30 / 0.97 | 27.30 / 2.93 |
| Scalar | sym | 8192 | 410.74 / 1.42 | 18.66 / 31.29 | 81.36 / 0.88 | 29.18 / 2.47 |
| Scalar | asym | 32768 | 412.84 / 1.43 | 54.03 / 10.96 | 82.66 / 0.97 | 27.40 / 2.92 |
| Scalar | sym | 32768 | 410.60 / 1.42 | 19.08 / 30.60 | 81.34 / 0.89 | 28.89 / 2.49 |
| AVX2 | asym | 1024 | 40.56 / 14.60 | 13.06 / 45.34 | 16.13 / 4.96 | 13.45 / 5.95 |
| AVX2 | sym | 1024 | 36.91 / 15.82 | 11.62 / 50.26 | 14.84 / 4.85 | 11.98 / 6.01 |
| AVX2 | asym | 8192 | 40.91 / 14.47 | 13.24 / 44.72 | 16.22 / 4.93 | 13.55 / 5.91 |
| AVX2 | sym | 8192 | 37.46 / 15.59 | 11.63 / 50.23 | 14.92 / 4.83 | 12.08 / 5.96 |
| AVX2 | asym | 32768 | 41.16 / 14.38 | 13.53 / 43.76 | 16.22 / 4.93 | 13.54 / 5.91 |
| AVX2 | sym | 32768 | 37.56 / 15.55 | 12.11 / 48.22 | 14.91 / 4.83 | 12.09 / 5.96 |

On the seeded test distribution shifted by +4, asymmetric packing measured
41.61 dB SNR and 0.06546 maximum absolute error. Symmetric packing measured
26.04 dB and 0.35110.
