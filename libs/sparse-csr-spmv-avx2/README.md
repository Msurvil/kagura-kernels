# sparse-csr-spmv-avx2

MIT-licensed C++20 static library for single-precision sparse multiplication.
It uses only the standard library and compiler intrinsics. Valid SpMV and
SpMM calls allocate no heap memory.

## Build and test

Use CMake 3.21+ with GCC, Clang or MSVC. For a single-configuration build, run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_spmv

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DSPARSE_SANITIZE=ON -DSPARSE_BUILD_BENCHMARK=OFF
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

Sanitizers require GCC or Clang. With Visual Studio, use `--config Release`
on the build and `-C Release` on CTest. Set `-DSPARSE_ENABLE_AVX2=OFF` for
a scalar-only build.

## Use

Add the project with `add_subdirectory(sparse-csr-spmv-avx2)` and link
`sparse::spmv`. All kernels compute `Y = alpha * A * X + beta * Y`.

```cpp
#include <sparse/spmv.hpp>
#include <array>

int main() {
    const std::array<float, 6> a{2, 0, 1, 0, 3, 0};
    const auto csr = sparse::dense_to_csr(2, 3, a);
    const auto bsr = sparse::csr_to_bsr4x4(csr);
    const std::array<float, 3> x{1, 2, 3};
    std::array<float, 2> y{};
    sparse::spmv_csr_f32(csr, x, y);
    sparse::spmv_bsr4x4_f32(bsr, x, y, 1, 1);  // y = {10, 12}

    const std::array<float, 6> batch{1, 2, 3, 4, 5, 6};
    std::array<float, 4> out{};
    sparse::spmm_bsr4x4_f32(bsr, 2, batch, out);
    return y == std::array<float, 2>{10, 12} &&
           out == std::array<float, 4>{5, 6, 14, 15} ? 0 : 1;
}
```

- Dense conversion uses row-major storage. `dense_to_bsr4x4` converts directly and `to_dense` accepts either format.
- `Csr` and `Bsr4x4` own their arrays. Both constructors take `(rows, cols, row_ptr, col_idx, values, require_sorted = true)`. Dimensions fit signed 32 bits. Zero-based `size_t` offsets count entries or whole blocks. Column indices are `int32_t`. Each BSR block contains 16 row-major floats with zero padding beyond the logical edges.
- Construction checks offsets, lengths, bounds, padding and strictly increasing columns. Pass `false` to allow unsorted and repeated columns. Repeated entries add. Use either type's static `valid_structure` with spans for a nonthrowing check. Invalid structures or operand lengths throw `std::invalid_argument`.
- Supply disjoint, unpadded X and Y spans. SpMM stores 1–8 contiguous vectors at `X[b * cols + j]` and `Y[b * rows + i]`. Defaults are `alpha = 1`, `beta = 0` and `Backend::Auto`. Zero beta skips reading Y. Zero alpha skips A's values and X.
- Auto selects AVX2/FMA when the CPU and OS support it. CSR gathers eight entries at a time and finishes each row with a scalar tail. BSR processes four rows together with contiguous loads. Force `Backend::Scalar` or `Backend::AVX2` as the last argument. Forced AVX2 throws `std::runtime_error` when `avx2_available()` is false.

Tests require bitwise agreement between backends within each format. They
check exactly representable cases against dense FP64 results and bound
roundoff for general FP32 inputs. CSR and BSR use different reduction orders.

## Measured SpMV

AMD Ryzen 7 5800X VM, GCC 13.3 `-O3`, AVX2/FMA, one thread, 4096×4096.
Each cell gives **ms / GB/s / GFLOP/s**, median of 11 calls after two warmups.
The benchmark checks every timed result against scalar dense GEMV.

| Nonzero pattern | Zeros | CSR | BSR 4×4 | Dense AVX2 |
|---|---:|---:|---:|---:|
| Random entries | 80% | 1.350 / 19.92 / 4.97 | 2.309 / 30.02 / 14.13 | 2.259 / 29.71 / 14.85 |
| Random entries | 90% | 0.691 / 19.47 / 4.86 | 1.921 / 30.24 / 14.23 | 2.289 / 29.32 / 14.66 |
| Random entries | 95% | 0.328 / 20.57 / 5.12 | 1.261 / 31.66 / 14.90 | 2.231 / 30.08 / 15.04 |
| Full 4×4 blocks | 80% | 1.143 / 23.52 / 5.87 | 0.180 / 79.31 / 37.30 | 1.989 / 33.74 / 16.87 |
| Full 4×4 blocks | 90% | 0.590 / 22.80 / 5.69 | 0.098 / 72.92 / 34.27 | 2.074 / 32.35 / 16.18 |
| Full 4×4 blocks | 95% | 0.300 / 22.49 / 5.60 | 0.046 / 77.94 / 36.59 | 2.097 / 32.00 / 16.00 |

GB/s counts matrix storage including indices and offsets, excluding X and Y.
Cache reuse affects these rates. GFLOP/s counts two operations per stored
float, including zeros. Compare times across formats. At 95% sparsity,
random entries occupied 586,833 blocks versus 52,429 for clustered entries.
