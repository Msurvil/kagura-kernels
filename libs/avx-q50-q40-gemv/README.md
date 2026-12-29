# avx-q50-q40-gemv

Single-threaded C++20 GEMV and small-batch GEMM for Q4_0 and Q5_0 weights.
The MIT-licensed static library has no third-party dependencies. Quantization,
dequantization and multiplication use caller-owned storage with no heap allocations.

## Build and test

Use CMake 3.21+ with GCC, Clang or MSVC. For a single-configuration build run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
./build/bench_q40_q50
```

With Visual Studio add `--config Release` to the build and `-C Release` to CTest.
The executable is in `build/Release`. For ASan and UBSan on Linux run

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DAVXQ_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

CMake probes SIMD intrinsics and sets ISA flags per source file. Runtime dispatch
checks CPUID and OS support for XMM/YMM state. It prefers AVX-VNNI, then AVX2,
then scalar. Both SIMD paths require AVX2 and F16C. CTest skips unavailable
backends. Use `-DAVXQ_ENABLE_SIMD=OFF` to build only the portable path.

## Use

Add this directory with `add_subdirectory` and link `avxq::avxq`. Given a weight
matrix W of shape N × K, `gemm` writes Y = X Wᵀ for X of shape M × K and Y of
shape M × N. All arrays are contiguous and row-major. M ranges from 1 to 16.
K must be a multiple of 32. Use `gemv(w, x, y)` for M = 1.

```cpp
#include <avxq/gemv.hpp>
#include <array>

int main() {
    using namespace avxq;
    std::array<float, QK> row{};
    row.fill(-1.0f);
    std::array weights{quantize_q5_0(row)};
    MatrixViewQ5_0 w{weights, 1, QK};

    std::array<float, 2 * QK> input{};
    input.fill(1.0f);
    std::array<BlockQ8_0, 2> x{};
    std::array<float, 2> y{};
    if (quantize_q8_0(input, x) != Status::Ok) return 1;
    return gemm(w, x, y, 2) == Status::Ok ? 0 : 1;
}
```

Allocate N × (K/32) weight blocks and M × (K/32) Q8_0 scratch blocks.
Views borrow storage. Keep outputs disjoint from inputs. A zero-width product
writes zeros. Invalid dimensions, short buffers and unavailable explicit backends
return an error without writing outputs. Pass a final `Backend` argument to
override `Auto` for multiplication. Quantizers dispatch independently.

Each block starts with a binary16 scale stored as `uint16_t`. In Q4_0 (18 bytes)
and Q5_0 (22 bytes), byte i of `qs` holds codes i and i+16 in its low and high
nibbles. Q5_0 inserts four bytes before `qs` with bit i of the little-endian
field supplying code i's fifth bit. Subtract 8 or 16 respectively, then multiply
by the scale. Q8_0 (34 bytes) uses signed bytes directly. Quantizers accept
finite FP32 values in [−65504, 65504]. `dequantize(block, out)` expands 32 floats.

## Measurements

AMD Ryzen 7 5800X VM, GCC 13.3, Release `-O3`, automatic dispatch to AVX2.
Each cell gives **ms / effective GB/s** for one batch, median of 11 calls after
two warmups. Effective bandwidth counts the compressed weight matrix once per
call, independent of M. Timings exclude allocation and quantization.

| Weights | N × K | M = 1 | M = 4 | M = 8 | M = 16 |
|---|---|---:|---:|---:|---:|
| Q4_0 | 4096 × 4096 | 0.690 / 13.680 | 1.896 / 4.977 | 4.057 / 2.326 | 8.129 / 1.161 |
| Q5_0 | 4096 × 4096 | 0.955 / 12.080 | 2.115 / 5.454 | 4.561 / 2.529 | 9.144 / 1.261 |
| Q4_0 | 5120 × 2304 | 0.485 / 13.676 | 1.342 / 4.946 | 2.832 / 2.343 | 5.619 / 1.181 |
| Q5_0 | 5120 × 2304 | 0.677 / 11.974 | 1.491 / 5.439 | 3.169 / 2.559 | 6.336 / 1.280 |

Pass `scalar`, `avx2` or `avx-vnni` to `bench_q40_q50` to select a kernel.
This host lacks AVX-VNNI, so its kernel was compiled but could not be timed.
