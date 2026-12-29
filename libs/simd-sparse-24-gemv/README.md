# simd-sparse-24-gemv

A zero-dependency C++20 static library for exact 2:4 magnitude pruning,
FP32 and FP16 compression, and FP32 sparse GEMV. MIT licensed.

## Build and test

Use CMake 3.21+ with GCC, Clang, or MSVC. The AVX2/FMA flags apply only to
the SIMD translation units. Set `-DSPARSE24_ENABLE_AVX2=OFF` for a scalar build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_sparse_24

# ASan and UBSan with GCC or Clang
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSPARSE24_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

For Visual Studio generators, pass `--config Release` to the build and
`-C Release` to CTest. The benchmark is in `build/Release`.

## API

Link the CMake target `sparse24` and include [sparse24.hpp](include/sparse24.hpp).
For row-major weights `W[N,K]`, the kernel computes `Y[M,N] = X[M,K] × Wᵀ`
with `1 ≤ M ≤ 8`, positive dimensions, and `K` divisible by four.

```cpp
#include <sparse24.hpp>

int main() {
    using namespace sparse24;
    constexpr Shape shape{1, 4};
    float dense[]{-3, 1, 2, 4}, weights[2], x[]{1, 2, 3, 4}, y[1];
    std::uint8_t meta[1];
    if (compress_24_f32(shape, dense, weights, meta) != Status::Ok) return 1;
    if (gemv_sparse_24_f32(shape, 1, weights, meta, x, y) != Status::Ok) return 1;
    return y[0] == 13 ? 0 : 1;
}
```

Use `compressed_size(shape)` for weight element and metadata byte counts.
The caller owns every buffer. Writable spans must be disjoint from all other
spans. No SIMD alignment or scratch space is required. Invalid shapes, short
buffers, malformed metadata and unavailable backends return a status before
output changes. The last argument defaults to `Backend::Auto`, which checks
AVX2, FMA and OS vector support. Pass `Backend::Scalar` or `Backend::AVX2`
to force a path.

## Packed format

- Each four-column group keeps the two largest signless IEEE bit patterns.
  Equal magnitudes favor lower columns. NaNs rank above infinity. The
  `_f16` functions use binary16 bits in `std::uint16_t`. Both formats preserve
  retained bits and decompress dropped positions to positive zero.
- Rows form blocks of eight with a compact final block. Within each block,
  weights use `[column group][first or second position][row]` order. Metadata
  follows `[column group][row]` order. The nibble `i0 | (i1 << 2)` encodes
  `0 ≤ i0 < i1 ≤ 3` as hex `4, 8, 9, C, D, E`. Pack low nibble first and
  zero the unused high nibble in the final byte.
- Storage is `N*K/2` weights plus `ceil(N*K/8)` bytes. At 4096×4096, FP32
  uses 32 MiB of weights and 2 MiB of metadata, down from 64 MiB dense.
- AVX2 permutes activations into eight output lanes directly from the packed
  indices. Both backends accumulate in column order with fused multiply-adds
  and normalize zero results to +0. Dense parity assumes finite inputs and
  standard IEEE rounding. Avoid fast-math.

## Measured GEMV performance

AMD Ryzen 7 5800X, GCC 13.3, `-O3`, AVX2/FMA, one thread, FP32 4096×4096.
Each entry is the median of 15 timed calls after warmup. Both kernels use the
same pruned matrix and eight-row blocking. Timing excludes packing and includes
sparse metadata validation. The benchmark checks bitwise equality after each
pair of calls. Effective GB/s counts the stored matrix, metadata if present,
input and output once per call. Speedup is dense time divided by sparse time.

| M | Dense ms | Dense GB/s | Sparse ms | Sparse GB/s | Speedup |
|--:|---------:|-----------:|----------:|------------:|--------:|
| 1 | 1.937 | 34.67 | 1.115 | 32.00 | 1.74× |
| 4 | 2.142 | 31.39 | 1.677 | 21.34 | 1.28× |
| 8 | 3.744 | 18.00 | 2.371 | 15.15 | 1.58× |
