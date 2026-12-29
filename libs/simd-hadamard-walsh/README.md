# simd-hadamard-walsh

A standalone [MIT-licensed](LICENSE) C++20 library for rotating activation and weight
vectors before quantization. It has no third-party dependencies and allocates no
heap memory during transforms.

## Build and test

Use CMake 3.21 or newer with GCC, Clang or MSVC.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2 --config Release
ctest --test-dir build -j2 -C Release --output-on-failure
./build/bench_fwht
./build/bench_fwht --scalar
```

For Visual Studio generators, run `build/Release/bench_fwht.exe`. To disable
the SIMD backend at build time, set `-DSHW_ENABLE_AVX2=OFF`. For ASan and UBSan
on GCC or Clang, use a separate directory.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSHW_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

## Use

Add this directory with CMake's `add_subdirectory` and link `shw::shw`.
The [public header](include/simd_hadamard_walsh.hpp) declares the complete API.

```cpp
#include <simd_hadamard_walsh.hpp>
#include <array>

int main() {
    std::array<float, 16> x{0, 0, 0, 1000}, y{};
    std::array<std::uint8_t, 2> signs{0x89, 0x51};

    if (shw::fwht_f32(x.data(), y.data(), x.size()) != shw::Status::Ok) return 1;
    // Every coordinate of y has magnitude 250. A second FWHT recovers x.
    if (shw::fwht_f32(y.data(), y.size()) != shw::Status::Ok) return 1;
    return shw::randomized_hadamard_rotate(x.data(), signs, x.size()) == shw::Status::Ok ? 0 : 1;
}
```

- `N` can be any power of two from 1 through 65,536. The default Sylvester-order
  transform uses `1/sqrt(N)`. It preserves norms and dot products up to rounding.
  Pass `false` for the unnormalized transform whose square is `N I`.
- Rotation computes `H D x`. Set bit `i % 8` of byte `i / 8` to negate input
  coordinate `i`. Supply at least `(N + 7) / 8` bytes. Reuse the same mask for
  matching activations and weights. The inverse applies `H` first, then `D`.
- `fwht_f32_rows(data, M, N)` and `randomized_hadamard_rotate_rows(data, signs, M, N)`
  process contiguous rows with one shared mask for rotation. Both accept separate
  input and output pointers in place of `data`. Buffers may be identical or
  disjoint. Keep the mask separate from the output. Zero rows are a no-op.
- `fwht_fp16`, `fwht_bf16` and the matching `randomized_hadamard_rotate_fp16` and
  `_bf16` wrappers take one row of `uint16_t` storage bits in place. They use
  float32 scratch on the stack (512 B to 256 KiB by size) and round once to
  nearest, ties to even. The float32 paths need no row-sized scratch buffer.
- The optional last argument selects `Backend::Auto`, `Scalar` or `AVX2`.
  Auto checks CPU and OS support for AVX2 and FMA. Forcing an unavailable
  backend returns `Status::UnsupportedBackend`. Errors leave the output unchanged.

The SIMD path uses unrolled 8–128 point butterflies and combines 64-point blocks
in 16 KiB tiles with iterative radix-4 and radix-2 passes. At 128 points the
compiler can spill some vectors to the stack. Only the SIMD source is compiled
with AVX2 and FMA enabled.

## Measurements

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, `-O3`, one thread, **M = 8**.
Times are medians of nine samples on warm in-place float32 buffers. Throughput
columns refer to the normalized AVX2 FWHT.

| N | Scalar ns/row | AVX2 ns/row | GB/s | GFLOP/s | AVX2 rotation ns/row |
|--:|--:|--:|--:|--:|--:|
| 64 | 55.88 | 9.19 | 55.73 | 48.77 | 14.10 |
| 128 | 110.67 | 19.98 | 51.24 | 51.24 | 30.55 |
| 256 | 258.90 | 45.34 | 45.17 | 50.81 | 63.08 |
| 1024 | 1065.82 | 184.81 | 44.33 | 60.95 | 245.81 |
| 4096 | 4496.79 | 865.86 | 37.84 | 61.50 | 1027.75 |

`bench_fwht` reports both kernels for M = 1, 8 and 64. Effective GB/s counts
one float32 read and write per element. GFLOP/s counts `N * (log2(N) + 1)`
arithmetic operations per row including scaling. Bitwise sign flips are excluded.
