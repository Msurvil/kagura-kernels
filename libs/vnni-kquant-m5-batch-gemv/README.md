# vnni-kquant-m5-batch-gemv

A standalone MIT C++20 library for multiplying a packed weight matrix by 1–8 pre-quantized vectors. The x86-64 dispatcher checks CPUID and OS support for YMM state. It prefers AVX-VNNI, falls back to AVX2, and uses a scalar implementation on other CPUs. Only the two SIMD translation units enable those instructions.

## Use

Link the CMake target `kquant` and include `<kquant/kquant.hpp>`. For one 256-column row and five tokens, this example multiplies a row of ones by five constant vectors.

```cpp
#include <kquant/kquant.hpp>
#include <array>

int main() {
    kquant::SB4 w{};
    std::array<std::uint8_t, 256> codes;
    codes.fill(1);
    if (!kquant::pack_codes(w, codes)) return 1;
    w.scale = 1;
    for (auto& s : w.scales) s = 1;

    std::array<kquant::Q8_1, 40> x;
    std::array<float, 32> values;
    for (int m = 0; m < 5; ++m) {
        values.fill(float(m + 1));
        for (int g = 0; g < 8; ++g)
            x[m * 8 + g] = kquant::quantize(values);
    }
    std::array<float, 5> y;
    kquant::Engine engine;
    engine.gemv<kquant::SB4>({1, 256, 5}, {&w, 1}, x, y);
    return y[0] == 256.f ? 0 : 1;
}
```

For shape `{I, H, M}`, provide exactly `I × (H/256)` weight blocks in row order, `M × (H/32)` activation blocks in token order and `I × M` output floats in row order. Output must be disjoint from both inputs. H must be positive and divisible by 256. Zero rows are allowed. Invalid sizes, unavailable explicit backends and nonfinite inputs to `quantize` throw `std::invalid_argument`.

Construct `Engine(threads)` once per concurrent caller. The calling thread participates. Additional workers start at construction and own contiguous row pairs. Valid GEMV calls allocate no heap storage. Each active thread uses at most 50 KiB for transposed activation panels in slices of up to 20 super-blocks.

## Layout and arithmetic

Weights have eight groups of 32 consecutive values. For code `u` and group `g`, let `s = scale * scales[g]`. The arrays and FP32 factors follow the packed bytes in the order declared in the header.

| Type | Low / high bytes | Group metadata | FP32 factors | Bytes | Value |
|---|---:|---|---|---:|---|
| SB4 | 128 / 0 | 8 u8 scales, 8 u8 mins | scale, min_scale | 152 | s × u − min_scale × mins[g] |
| SB5 | 128 / 32 | 8 u8 scales, 8 u8 mins | scale, min_scale | 184 | s × u − min_scale × mins[g] |
| SB6 | 128 / 64 | 8 i8 scales | scale | 204 | s × (u − 32) |

`pack_codes` accepts 256 logical codes in order and preserves metadata. It returns false without modifying the block if any code exceeds its bit width. For position `j` within group `g`, set `t = j / 4` and `b = 4*g + j%4`. The low nibble occupies bits starting at `4*(t%2)` in `low[32*(t/2)+b]`. SB5 adds bit `t` of `high[b]`. SB6 adds the two bits starting at `2*(t%4)` in `high[32*(t/4)+b]`.

Each 40-byte Q8_1 holds 32 signed bytes, an FP32 scale and the exact int32 byte sum. Quantization rounds to nearest with ties away from zero using the group peak divided by 127. All-zero groups use scale zero. Each group contributes
`(s * x.scale) * dot(u, x.qs) − (bias * x.scale) * x.sum_q`,
where bias is the minimum term for SB4/SB5 and `32*s` for SB6.

Each YMM lane accumulates one exact 32-element integer dot over eight stripes. The largest AVX2 pair magnitude is 16,128, so the signed 16-bit intermediate cannot saturate. FP32 sums stay in registers until the slice ends. Both row counts have an unrolled M=1 path. For M=5, paired rows use 3+2 tokens to leave room for unpacking. Single rows process five together except for the Clang SB5/SB6 paths, which use 3+2.

## Build and verify

Use a C++20 toolchain and CMake 3.20 or later. The commands below use the workspace build wrapper. Outside this workspace omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/kquant_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DKQUANT_SANITIZE=ON -DKQUANT_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For MSVC 19.44 use an x64 build and select Release with `--config Release` and `ctest -C Release`. The combined sanitizer option is for GCC and Clang. On Linux x86-64 the Release assembly test uses the toolchain disassembler to check dot instructions, vector stack accesses and calls inside each micro-kernel.

`Backend::scalar` shares decoded codes across tokens and uses the SIMD reduction order. `float_reference<W, float>` and `float_reference<W, double>` multiply decoded weights by the original FP32 inputs. The benchmark checks maximum absolute error against scalar Q8, cosine against the FP32 reference and speedup of at least 3× on each available SIMD backend.

## Host measurements

Linux x86-64, 5800X, GCC 13.3 Release, one thread, H=5120, I=2304, seed 7321. Times are per batch, including activation transposition. Packing and quantization are outside the timer. Each timing is the median of seven intervals of at least 8 ms after warm-up. One MAC counts one weight times one activation added to the output. This host exposes AVX2 only, so native VNNI timing is unavailable.

| Format | M | Scalar µs | AVX2 µs | Speedup | GMAC/s |
|---|---:|---:|---:|---:|---:|
| SB4 | 1 | 11489.42 | 216.73 | 53.01× | 54.43 |
| SB4 | 2 | 13854.72 | 315.82 | 43.87× | 74.70 |
| SB4 | 4 | 19619.88 | 600.16 | 32.69× | 78.62 |
| SB4 | 5 | 24618.75 | 699.68 | 35.19× | 84.30 |
| SB4 | 8 | 34637.12 | 1087.34 | 31.85× | 86.79 |
| SB5 | 1 | 15783.92 | 313.44 | 50.36× | 37.64 |
| SB5 | 2 | 18446.25 | 401.09 | 45.99× | 58.82 |
| SB5 | 4 | 23433.96 | 744.16 | 31.49× | 63.41 |
| SB5 | 5 | 28578.16 | 862.29 | 33.14× | 68.40 |
| SB5 | 8 | 39778.94 | 1333.51 | 29.83× | 70.77 |
| SB6 | 1 | 20405.22 | 302.87 | 67.37× | 38.95 |
| SB6 | 2 | 29364.22 | 434.15 | 67.64× | 54.34 |
| SB6 | 4 | 33772.07 | 805.13 | 41.95× | 58.61 |
| SB6 | 5 | 30590.75 | 777.11 | 39.36× | 75.90 |
| SB6 | 8 | 40010.44 | 1179.39 | 33.92× | 80.02 |

Across these 15 measurements the lowest cosine was 0.999992444 and the largest absolute Q8 error was 0. The broader parity suite reached a minimum cosine of 0.999969716 with zero Q8 error. The allocation test counted zero C++ allocations during valid calls with one and three threads.

The assembly check found no vector stack traffic in 48 GCC and 44 Clang micro-kernels across both backends. A separate temporary check emulated the VNNI dot instruction in the compiled GCC kernels. All 72 cases matched scalar Q8. Native VNNI performance and Windows builds remain unverified.
