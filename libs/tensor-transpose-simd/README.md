# tensor-transpose-simd

MIT-licensed C++20 transposes, tensor permutations and weight packing. The library
has no external dependencies. All transforms use caller-owned buffers and allocate
no heap memory. FP32, FP16/BF16 and INT8/FP8 values move bit for bit.

## Build and test

Use CMake 3.21+ with GCC, Clang or MSVC. These commands use a single-configuration generator.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_transpose

# GCC or Clang, ASan + UBSan
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTTS_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

For Visual Studio, pass `--config Release` to the build and `-C Release` to CTest.
To embed the library, use `add_subdirectory(tensor-transpose-simd)` and link
`tensor_transpose_simd::tensor_transpose_simd`.

## Layouts and dispatch

```cpp
#include <tensor_transpose_simd.hpp>

namespace tts = tensor_transpose_simd;

int main() {
    float a[17 * 32]{}, transposed[31 * 17]{};
    tts::transpose_f32(a, transposed, 17, 31, 32, 17);

    constexpr std::array<std::size_t, 4> shape{2, 7, 3, 8}, order{0, 2, 1, 3};
    float bthd[2 * 7 * 3 * 8]{}, bhtd[2 * 3 * 7 * 8]{};
    if (!tts::permute(bthd, bhtd, shape, order)) return 1;

    float packed[tts::packed_elements(17, 31)]{};
    tts::pack_k_tile(a, packed, 17, 31, 32);
}
```

All strides and leading dimensions count **elements**. Use disjoint buffers,
distinct output addresses and sizes/offsets that fit the address space.
No SIMD alignment is required. Zero extents are no-ops.

- `transpose_f32`, `transpose_u16` and `transpose_u8` take `float`, `uint16_t`
  and `uint8_t` storage. They map `src[r * src_ld + c]` to `dst[c * dst_ld + r]`.
  Use `src_ld >= cols` and `dst_ld >= rows`. The 64×64 cache blocks contain
  8×8 FP32 or 16×16 integer AVX2 tiles and scalar edges.
- `permute_nd(src, dst, shape, src_strides, dst_strides, order)` accepts spans of
  `size_t` for shape and order, and `ptrdiff_t` for strides. Output axis `i`
  comes from input axis `order[i]`. Each stride vector follows its own layout.
  Pointers start at logical index zero, so negative strides and broadcast input
  axes work. Swapped unit-stride axes use matrix transpose. A shared dense axis
  uses `memcpy`. Other views use strided copies. `permute` computes dense strides.
  Both return `false` on an invalid permutation or rank mismatch.
- `pack_tile_4x8(src, packed, ld)` maps `src[r * ld + k]` to `packed[4 * k + r]`.
  `unpack_tile_4x8(packed, dst, ld)` reverses it. For a rows×K matrix, use
  `pack_k_tile` and `unpack_k_tile` with `ld >= K`. Packed order is
  `[ceil(rows/4)][ceil(K/8)][8][4]`, with zeros in unused slots.

The optional last argument is `Backend::Auto`, `Scalar` or `AVX2`.
`resolve_backend()` reports the default. Only the SIMD source is compiled for
AVX2. Runtime CPU and OS checks fall back to Scalar even on an explicit AVX2
request. Configure with `-DTTS_ENABLE_AVX2=OFF` to omit SIMD entirely.

## Measured bandwidth

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, Release `-O3`, one thread.
Each cell gives **Scalar / Auto (AVX2)** in decimal GB/s. The benchmark counts
one read and one write, warms up each case, then takes the median of seven
samples of at least 128 MiB each. Repeated buffers can stay in cache.

| Layout | FP32 | FP16 | INT8 |
|---|---:|---:|---:|
| 1024×1024 | 19.92 / 15.43 | 9.44 / 33.68 | 4.95 / 27.34 |
| 4096×4096 | 8.99 / 11.19 | 4.58 / 10.63 | 2.52 / 8.92 |
| 4096×128 | 29.48 / 35.03 | 10.32 / 26.64 | 4.82 / 14.67 |
| BTHD → BHTD (4×512×32×128) | 19.68 / 19.67 | 26.01 / 25.46 | 40.29 / 43.12 |

The attention permutation copies contiguous 128-element vectors in both modes.
The scalar 4×4 kernel was faster for 1024×1024 FP32 on this machine.
