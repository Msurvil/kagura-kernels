# cpu-moe-quant-act-parallel

A standalone MIT C++20 library for quantizing row-major MoE activations to block-32 Q8_1. It accepts FP32 or BF16 batches with 1–64 tokens and 2048–8192 elements per token. Only the C++ standard library and platform threading support are required.

## Use

Add this directory with `add_subdirectory` and link `moe_quant::moe_quant`. Keep a dispatcher alive across inference steps.

```cpp
#include <moe_quant/dispatcher.hpp>
#include <vector>

int main() {
    namespace mq = moe_quant;
    mq::ParallelQuantDispatcher pool(4);  // includes the caller
    std::vector<float> x(5 * 5120, 1.0f);
    const mq::CacheKey key{7, 42, 0x1f};  // layer, step, token mask

    auto a = pool.quantize_cached(key, x, 5, 5120);
    auto b = pool.quantize_cached(key, x, 5, 5120);
    return &a.block(0, 0) == &b.block(0, 0) && pool.stats().cache_hits == 1 ? 0 : 1;
}
```

- Pass exactly `M * H` elements. For BF16, use `mq::BFloat16{bits}` or `mq::BFloat16::from_float(x)`. Invalid dimensions or lengths throw `std::invalid_argument`.
- The dispatcher keeps **one cached batch**. The mask identifies the supplied compact rows. It does not select or reorder them. A matching key, shape and input type skip all work, even if the input address changes. Change the key or call `invalidate_cache()` when contents change. Plain `quantize` always computes and invalidates the cache.
- Concurrent experts may request and read the same cached batch. A `BatchView` borrows the dispatcher’s buffer. Finish reading before the next cache miss, plain quantization or dispatcher destruction. Use separate dispatchers for overlapping batches.

## Quantization and scheduling

Each 72-byte `Block32` holds 32 signed bytes `q` in [−127, 127], 32 unsigned bytes `uint8_offset = q + 128`, the signed `sum_i32` and a `scale_f32`. Reconstruct a lane with `q[i] * scale_f32`. Missing lanes and non-finite inputs represent zero. All-zero blocks have scale zero.

For a nonzero absolute maximum `p`, the scale is `p / 127`. Round the product of each input and the FP32 multiplier `127 / p` once to the nearest integer, ties to even. The AVX2 kernel uses FMA for this rounding. The scalar reference uses a double-precision product. For peaks below 2⁻¹²⁰ the multiplier uses double precision and the range has a floor of 127 times the least positive FP32 subnormal. Use the default floating-point environment with gradual underflow and round-to-nearest.

`quantize_block(span, Backend::scalar)` selects the reference for 0–32 lanes. The automatic backend checks AVX2, FMA and OS state support at runtime, falling back to scalar. Explicit `Backend::avx2_fma` throws if unavailable. Set `MOE_QUANT_AVX2=OFF` for a scalar-only build.

The constructor reserves 1.125 MiB of output and starts the worker pool. Valid calls allocate no heap storage. Single-token batches and batches below 8192 elements run on the caller without signaling workers. Larger batches split the flattened (token, chunk) range across the team. Each chunk owns eight blocks on nine complete 64-byte lines, so workers never share an output line. `view.chunk(token, index)` exposes only valid blocks, including in a partial final chunk.

## Build and test

Use CMake 3.21 or newer. The commands below use the workspace build-slot wrapper. Outside this workspace invoke CMake and CTest directly. With a multi-configuration generator add `--config Release` to the build and `-C Release` to CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/quant_act_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMOE_QUANT_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The combined sanitizer option requires GCC or Clang. Eight tests check block values, tails, exact backend parity, scheduling and alignment, cache reuse, hot-path allocations, bounds and concurrent readers.

## Measured latency and throughput

Release run on a Linux x86-64 VM with four logical CPUs, GCC 13.3 and AVX2/FMA. The benchmark uses fixed inputs at H = 5120, 24 warmups and the median of nine timed samples of repeated uncached batches. GB/s counts input bytes only. Speedup divides the one-thread latency by the measured latency for the same type and M.

T1–T8 show **µs per batch** by configured thread count. The final columns give four-thread throughput and speedup. The executable prints all three metrics for every configuration.

| Type | M | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T4 GB/s | T4 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 1.237 | 1.397 | 1.245 | 1.253 | 1.258 | 1.258 | 1.247 | 1.246 | 8.174 | 0.988× |
| BF16 | 4 | 4.948 | 2.725 | 1.906 | 1.433 | 10.086 | 9.561 | 15.675 | 14.083 | 28.589 | 3.454× |
| BF16 | 5 | 6.160 | 3.359 | 2.514 | 1.890 | 12.283 | 10.649 | 15.682 | 14.431 | 27.093 | 3.260× |
| BF16 | 8 | 9.933 | 5.359 | 3.686 | 2.726 | 15.390 | 13.677 | 17.499 | 15.418 | 30.053 | 3.644× |
| BF16 | 32 | 41.346 | 20.914 | 22.530 | 32.045 | 28.586 | 29.145 | 25.763 | 31.792 | 10.226 | 1.290× |
| FP32 | 1 | 1.178 | 1.170 | 1.169 | 1.178 | 1.177 | 1.178 | 1.177 | 1.177 | 17.390 | 1.000× |
| FP32 | 4 | 4.695 | 2.576 | 2.326 | 2.231 | 9.491 | 15.896 | 15.202 | 13.951 | 36.727 | 2.105× |
| FP32 | 5 | 5.814 | 3.241 | 2.251 | 1.648 | 11.775 | 10.657 | 9.902 | 14.155 | 62.121 | 3.527× |
| FP32 | 8 | 9.296 | 4.976 | 3.943 | 2.707 | 12.110 | 11.956 | 19.837 | 15.076 | 60.528 | 3.434× |
| FP32 | 32 | 37.913 | 19.428 | 13.156 | 10.453 | 35.796 | 27.955 | 30.869 | 32.121 | 62.693 | 3.627× |

M = 1 used one active thread throughout. For M ≥ 4, five to eight threads oversubscribed this host. Results depend on scheduling and CPU availability.
