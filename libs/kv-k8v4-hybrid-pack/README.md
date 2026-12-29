# kv-k8v4-hybrid-pack

A zero-dependency C++20 library for single-head attention over a packed KV cache.
At **D = 128**, one token uses **216 bytes** per head, down from 512 bytes for
FP16 K and V (57.8% less space). [MIT license](LICENSE).

## Build and test

Use CMake 3.20+ and a C++20 compiler. The default standalone build includes
CTest and the benchmark.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_k8v4
```

With MSVC's multi-configuration generator, run `build/Release/bench_k8v4.exe`.
To embed the library, use `add_subdirectory(kv-k8v4-hybrid-pack)` and link
`k8v4::k8v4`. Only the SIMD translation units use architecture-specific flags.
On x86, `resolve_backend()` selects AVX2 when CPUID reports AVX2 and FMA and the
OS enables YMM state. Otherwise even an explicit `Backend::AVX2` request falls
back to `Backend::Scalar`. Configure with `-DK8V4_ENABLE_AVX2=OFF` for scalar only.

## API and layout

```cpp
#include <k8v4/k8v4.hpp>
#include <array>

int main() {
    constexpr std::size_t d = 128, tokens = 2;
    std::array<float, d> query{}, out{};
    std::array<float, tokens * d> keys{}, values{};
    std::array<k8v4::BlockK8, tokens * d / 32> k{};
    std::array<k8v4::BlockV4, tokens * d / 32> v{};
    values.fill(1.0f);
    if (!k8v4::pack_k8(keys, k) || !k8v4::pack_v4(values, v)) return 1;
    return k8v4::attention_decode_k8v4(query, k, v, out) && out[0] == 1.0f ? 0 : 1;
}
```

Each row has D/32 consecutive blocks in token order. Metadata is native-endian
IEEE binary16. Each block quantizes its 32 dimensions independently.

| Block | Bytes | Stored fields | Reconstruction |
|---|---:|---|---|
| `BlockK8` | 34 | scale, 32 signed codes in [−127, 127] | scale × code |
| `BlockV4` | 20 | scale, minimum, 16 bytes of paired codes in [0, 15], even dimension low | minimum + scale × code |

K uses max absolute magnitude / 127 and V uses range / 15. Packing rounds
codes using the stored metadata and the default nearest-even rounding mode.
Metadata saturates at ±65504. Subnormal scales round up to avoid clipping peaks.
Zero K blocks and constant V blocks have zero scale and zero codes.

Use finite FP32 inputs, nonoverlapping spans and representable FP32 dot products.
`unpack_k8` and `unpack_v4` restore floats. `dot_q_k8(query, k)` and
`accum_v4(v, weight, out)` fuse dequantization with the dot or weighted addition.
Decode overwrites `out` with `softmax(Q Kᵀ / sqrt(D)) V` using online softmax,
O(1) scratch space and no heap allocation. D must be a positive multiple of 32.
Empty caches yield zeros. Shape errors return `false` without writing outputs
or a quiet NaN for the dot. Each function accepts an optional final `Backend`.

## Measurements

AMD Ryzen 7 5800X VM, GCC 13.3, Release `-O3`, one thread, D = 128.
Each cell shows **µs per full sequence / GB/s** (median of seven warmed batches).
Throughput counts just the cache bytes written by packing or read by each
operation. Both decoders use the same online softmax. The FP16 baseline uses
AVX2/FMA with F16C conversion on this host and ran faster at all three lengths.

| Operation | Cache | 1,024 tokens | 8,192 tokens | 32,768 tokens |
|---|---|---:|---:|---:|
| Pack K | K8 | 31.53 / 4.42 | 201.41 / 5.53 | 877.59 / 5.08 |
| Pack K | FP16 | 7.28 / 36.03 | 54.14 / 38.74 | 476.35 / 17.61 |
| Pack V | V4 | 39.05 / 2.10 | 311.63 / 2.10 | 1293.41 / 2.03 |
| Pack V | FP16 | 7.02 / 37.36 | 58.37 / 35.93 | 450.42 / 18.62 |
| Dot | K8 | 10.73 / 12.98 | 88.46 / 12.59 | 353.03 / 12.62 |
| Dot | FP16 | 4.36 / 60.13 | 35.67 / 58.79 | 152.76 / 54.91 |
| Accumulate | V4 | 14.11 / 5.81 | 113.48 / 5.78 | 454.40 / 5.77 |
| Accumulate | FP16 | 5.73 / 45.78 | 47.13 / 44.50 | 184.54 / 45.46 |
| Decode | K8V4 | 31.34 / 7.06 | 252.62 / 7.00 | 1010.10 / 7.01 |
| Decode | FP16 | 17.28 / 30.34 | 141.79 / 29.58 | 576.78 / 29.09 |

On seeded unit-variance inputs with 1,024 tokens and D = 64, 128, 192, 256,
cosine similarity against FP32 KV ranged from 0.99553 to 0.99738. The largest
absolute output error was 0.01194. Run `ctest --test-dir build -j1 -V` for
per-dimension results.

### ASan and UBSan on Linux

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j1 --output-on-failure
```
