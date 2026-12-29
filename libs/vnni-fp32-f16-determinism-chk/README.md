# vnni-fp32-f16-determinism-chk

A standalone MIT-licensed C++20 library for measuring GEMV error and checking
bitwise repeatability. It needs only the standard library and platform threads.

## Build and verify

Use CMake 3.20 or newer. The commands below use this workspace's optional
`oss-build-slot` scheduler. On other machines omit that prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
build-rel/determinism_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DPARITY_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For Windows x64 with MSVC 19.44 use `--config Release` on the build and
`-C Release` on CTest with a multi-configuration generator. The combined
sanitizer option targets GCC and Clang. Use `-DPARITY_ENABLE_SIMD=OFF` for
a scalar-only build. Consumers can use `add_subdirectory` and link `parity::parity`.

## Check a quantized matrix

```cpp
#include <parity/parity.hpp>

int main() {
    using namespace parity;
    std::array<float, 4 * 32> w{};
    std::array<float, 32> x{};
    generate(Pattern::normal, 42, w, x);
    std::array<double, 4> gold{};
    gold_gemv(w, x, gold);

    std::array<WeightBlock, 4> qw{};
    std::array<ActivationBlock, 1> qx{};
    for (std::size_t i = 0; i < 4; ++i)
        pack_weights(std::span{w}.subspan(i * 32, 32), std::span{qw}.subspan(i, 1));
    pack_activations(x, qx);

    std::array<float, 4> y{}, scratch{};
    const std::array<std::size_t, 2> counts{1, 4};
    auto runs = check_repeatability(y, scratch, counts, 3, [&](auto dest, auto n) {
        gemv(qw, qx, dest, {Backend::automatic, n});
    });
    DeterminismGate gate;
    gate.set(Kernel::int8, {.cosine_floor = .99, .max_abs_ceiling = .5, .overlap_floor = .66});
    auto report = gate.assess(Kernel::int8, evaluate(gold, y, 3), runs);
    return report.passed() ? 0 : 1;
}
```

## Numerical contracts

- `gemv` takes a row-major matrix, a shared vector and a disjoint output. The output length gives M. The vector length gives K in elements or packed blocks. Row workers never split a reduction. Zero columns produce zeros. Invalid dimensions and unsupported explicit backends throw `std::invalid_argument`.
- Runtime selection checks CPU and OS support. FP32, FP16 and BF16 use eight FP32 FMA lanes, a fixed reduction and a scalar tail. Encode both operands with `Fp16::from_float` or `Bf16::from_float` for nearest-even rounding. FP16 uses F16C and BF16 uses AVX2 widening. Scalar paths preserve the lane order. Use default rounding, gradual underflow and no fast math.
- `gold_dot` forms exact FP64 products of FP32 inputs, sums their significands in fixed-size storage and rounds once to FP64. This preserves tiny residuals after cancellation.
- `dot_i32` computes a raw signed-byte by unsigned-byte dot over 32 pairs. The AVX2 path splits high and low bits to avoid intermediate saturation. AVX-VNNI uses non-saturating integer dot instructions.
- Pack each row separately into `blocks_for(K)` blocks. Each finite block uses its own peak magnitude divided by 127, bounded below by the smallest positive float for nonzero blocks. Codes round halfway away from zero and clamp to ±127. Activations add 128. The last block pads with encoded zeros. Packed dots subtract the activation bias, apply both scales to each integer sum and accumulate in FP64 before returning FP32.
- SplitMix64 seeds the normal, outlier-channel, subnormal, alternating-sign, cancellation and power-law generators. Reuse the same seed, shape and math environment for reproducible inputs.

## Metrics and failures

`evaluate(reference, actual, k)` compares finite pairs and counts NaNs and infinities on both sides. It reports cosine, relative L2 error, maximum absolute error, maximum FP32 ULP distance, nearest-rank p99 relative error, overlap at k and Kendall tau on shared top entries. Rankings use descending value with lower index first. k is capped at the finite pair count. Fewer than two shared entries give tau 1. Inspect overlap alongside tau.

Two zero vectors have cosine 1, and exactly one zero vector gives 0. For relative errors a zero denominator gives 0 for zero error and infinity otherwise. ULP distance rounds the reference to FP32 and merges signed zeros. Repeatability compares every bit, including the sign of zero, and records the first differing run, thread count, index and bit patterns.

The gate requires a finite pair and defaults to rejecting any nonfinite input or failed repeat. Set thresholds per kernel. `report.failures()` lists each failed check, observed value and limit. Packing, dot products, serial GEMV and gate checks use no heap storage. For repeated metrics use `MetricsWorkspace::reserve(M)` and its `evaluate` method. Parallel GEMV creates workers per call.

## Measured Release results

Linux x86-64, Ryzen 7 5800X, GCC 13.3, AVX2 with FMA and F16C. The host lacked AVX-VNNI, so the integer timings use AVX2. The default CLI sweeps K = 256, 512, 1024, 2048, 4096, 8192 and every M from 1 through 8. It uses normal inputs seeded with `42 ^ K` and scales weights by 1/√K.

| Kernel | Median GB/s across shapes | µs at K=8192, M=8 | Lowest cosine vs FP64 | Largest absolute error vs FP64 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 51.43 | 7.647 | 0.99999999999982 | 8.950e-7 |
| FP16 | 23.73 | 7.709 | 0.999999808 | 7.678e-4 |
| BF16 | 24.66 | 7.716 | 0.999994799 | 5.783e-3 |
| INT8 | 20.94 | 4.177 | 0.999763998 | 2.047e-2 |

All 192 cases passed with full top-3 overlap and six bit-exact runs, three each at 1 and 4 requested threads, capped at M. The scalar-only build reproduced all reported parity metrics. Direct INT8 versus FP32 comparison gave a minimum cosine of 0.999764 and maximum absolute error of 0.0204654.

Timing uses eight warmups and the median of five serial batches. Effective GB/s counts matrix, vector and output bytes once per call, including packed scales. Cache reuse affects these rates. Packing, reference evaluation and repeat checks are outside timing.

Use `determinism_bench --help` for shape, seed, iteration, repeat, thread and integer backend options. CSV includes direct comparisons to INT8 in the last two columns. Exit codes are 0 for success, 1 for gate failure and 2 for invalid arguments or execution errors.
