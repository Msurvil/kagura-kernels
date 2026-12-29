# vnni-bf16-dot-unroll8-micro

A standalone MIT C++20 library for BF16-weight dot products and GEMV with FP32 or BF16 activations. The library allocates no heap memory. Only the vector translation unit requires AVX2 and FMA. Runtime dispatch falls back to scalar FP64 when the CPU or OS lacks support.

## Use

Link the CMake target `vnni_bf16`. All buffers are contiguous and caller-owned.

```cpp
#include <vnni/gemv.hpp>
#include <array>

int main() {
    using vnni::bf16;
    const std::array w{bf16::from_float(1), bf16::from_float(2),
                       bf16::from_float(3), bf16::from_float(4)};
    const std::array x{2.0f, -1.0f};
    std::array<float, 2> y{};
    if (!vnni::gemv({2, 2, 1}, w, x, y, vnni::kernel::unroll8_2row)) return 1;
    const float first = vnni::dot(w.data(), x.data(), x.size());
    return first == y[0] && y[1] == 2.0f ? 0 : 1;
}
```

- `shape{rows, k, tokens}` computes `Y[t,r] = dot(W[r,:], X[t,:])`. Row-major shapes are `W[rows][k]`, `X[tokens][k]` and `Y[tokens][rows]`. Output must be disjoint from both inputs.
- GEMV rejects token counts outside 1–8 and short spans before writing. Zero rows do nothing. Zero K writes zeros. Dot inputs must each contain K elements and may be null at K = 0.
- `bf16::from_float` rounds to nearest with ties to even and preserves NaNs. `bf16{bits}.to_float()` widens exactly. No vector alignment or padding is required.

## Kernels and accuracy

`unroll8`, `unroll8_2row` and `unroll8_4row` process 64 columns per iteration. Each 128-bit BF16 load widens to eight 32-bit lanes and shifts left by 16 bits. One activation vector feeds all rows in a tile. Eight independent FP32 FMA accumulators split into 8, 4 or 2 per row. Whole vectors and a zero-padded final fragment precede the reduction tree. Remaining rows use narrower tiles. Dot defaults to one row and GEMV to four.

`avx2_1acc`, `unroll2` and `unroll4` provide single-row comparisons. All vector kernels use the same post-reduction checks. An estimate based on lane magnitudes and accumulation depth triggers a vector FP64 retry for possible cancellation. Tiny or nonfinite sums use the scalar reference. Use standard IEEE rounding with gradual underflow enabled and fast math disabled.

`dot_reference` and `gemv_reference` compute exact products and sum left to right in FP64. `scalar_fp64` rounds that result to FP32. The strict parity test checks each output using `abs(actual - gold) / abs(gold)` and requires exact zero for zero gold. Across both activation types, all seven kernels, M = 1–8 and 28 widths through 16,385, the largest measured errors were **5.001e-6** for FP32 and **1.981e-6** for BF16. The 1e-5 threshold is empirical. Cancellation within a lane can escape detection, and FP32 has no uniform relative-error guarantee for arbitrary inputs.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. The commands use this workspace's `oss-build-slot` wrapper. Omit the prefix on other systems. For multi-configuration MSVC builds use `--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/bf16_unroll8_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVNNI_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The eight CTests cover conversion, dot, layout, parity, exceptional values, bounds, allocations and unaligned tails. The combined sanitizers target Linux. To exercise scalar dispatch alone, configure with `-DVNNI_ENABLE_AVX2=OFF -DVNNI_BUILD_BENCH=OFF`.

## Measured throughput

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread pinned with `taskset -c 1`. Each result is the median of seven samples on deterministic signed inputs. The benchmark also prints latency, speedup over one accumulator and maximum error. All benchmark outputs passed the same 1e-5 check, with a maximum of 6.5e-6.

- **L2** uses warmed 128 × 1,024 weights (256 KiB), with 128 calls per sample at M = 1 and 16 at M = 8.
- **Cold DRAM** uses I = 2,304 rows and H = K = 5,120 (22.5 MiB of weights). Each sample times one call after flushing and fencing weight and activation cache lines outside the timer.
- Each multiply-add counts as two FLOPs. Logical GB/s counts W, X and Y once per call, including when tokens reuse weights. Speedups compare against scalar FP64 for the same case.

| M | X | Kernel | L2 GFLOP/s | L2 GB/s | L2 speedup | Cold GFLOP/s | Cold GB/s | Cold speedup |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|
| 1 | FP32 | scalar64 | 3.14 | 3.20 | 1.00× | 3.08 | 3.09 | 1.00× |
| 1 | FP32 | avx2-1acc | 19.90 | 20.25 | 6.33× | 12.76 | 12.78 | 4.14× |
| 1 | FP32 | unroll8-1row | 46.87 | 47.70 | 14.92× | 20.02 | 20.05 | 6.50× |
| 1 | FP32 | unroll8-2row | 39.66 | 40.36 | 12.62× | 18.23 | 18.26 | 5.92× |
| 1 | FP32 | unroll8-4row | 35.33 | 35.95 | 11.24× | 20.17 | 20.20 | 6.55× |
| 1 | BF16 | scalar64 | 2.66 | 2.69 | 1.00× | 2.69 | 2.69 | 1.00× |
| 1 | BF16 | avx2-1acc | 17.36 | 17.53 | 6.52× | 12.44 | 12.45 | 4.63× |
| 1 | BF16 | unroll8-1row | 29.39 | 29.67 | 11.04× | 19.57 | 19.59 | 7.29× |
| 1 | BF16 | unroll8-2row | 32.01 | 32.32 | 12.03× | 19.29 | 19.31 | 7.18× |
| 1 | BF16 | unroll8-4row | 33.78 | 34.11 | 12.69× | 19.12 | 19.14 | 7.12× |
| 8 | FP32 | scalar64 | 3.12 | 0.44 | 1.00× | 3.10 | 0.39 | 1.00× |
| 8 | FP32 | avx2-1acc | 18.66 | 2.66 | 5.98× | 13.58 | 1.71 | 4.38× |
| 8 | FP32 | unroll8-1row | 40.06 | 5.71 | 12.85× | 34.45 | 4.35 | 11.11× |
| 8 | FP32 | unroll8-2row | 37.25 | 5.31 | 11.95× | 32.23 | 4.07 | 10.39× |
| 8 | FP32 | unroll8-4row | 37.37 | 5.33 | 11.99× | 29.92 | 3.78 | 9.65× |
| 8 | BF16 | scalar64 | 2.69 | 0.36 | 1.00× | 2.69 | 0.34 | 1.00× |
| 8 | BF16 | avx2-1acc | 16.55 | 2.23 | 6.14× | 12.95 | 1.63 | 4.82× |
| 8 | BF16 | unroll8-1row | 27.99 | 3.77 | 10.39× | 25.72 | 3.24 | 9.56× |
| 8 | BF16 | unroll8-2row | 30.84 | 4.16 | 11.45× | 27.01 | 3.40 | 10.04× |
| 8 | BF16 | unroll8-4row | 32.23 | 4.34 | 11.96× | 26.21 | 3.30 | 9.75× |
