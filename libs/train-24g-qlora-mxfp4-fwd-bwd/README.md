# train-24g-qlora-mxfp4-fwd-bwd

A standalone, single-threaded C++20 library for training low-rank adapters over frozen MXFP4 weights. The static library has no external dependencies. MIT licensed.

## Build and test

Use CMake 3.20 or newer. The commands below use the local build-slot wrapper. Omit `oss-build-slot` on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/qlora_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DQLORA_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

On multi-configuration generators, pass `--config Release` to the build and `-C Release` to CTest. Combined sanitizers require GCC or Clang. CMake consumers can use `add_subdirectory` and link `qlora::qlora`. Tests and the benchmark default to off in a subproject.

## One training step

```cpp
#include <qlora/qlora.hpp>
#include <array>

int main() {
    using namespace qlora;
    Plan<BFloat16> plan({1, 32, 1, 1}, 1.0f); // N, K, r, batch
    std::array<Block, 1> w{};
    w[0].scale = 127;
    w[0].data[0] = 0x02; // W[0,0] = 1
    std::array<BFloat16, 32> a{};
    a[0] = BFloat16(2.0f);
    std::array<BFloat16, 1> b{BFloat16(0.5f)};
    Weights<BFloat16> weights{w, a, b};

    std::array<float, 32> x{3}, da{}, dx{};
    std::array<float, 1> y{}, dy{1}, db{};
    std::array<float, 2> scratch{};
    Workspace<float> workspace(scratch);
    plan.forward(weights, x, y, workspace);
    plan.backward(weights, x, dy, {da, db, dx}, workspace);
    return y[0] == 6 && da[0] == 1.5f && db[0] == 6 && dx[0] == 2 ? 0 : 1;
}
```

All tensors are contiguous and row-major. Each base row has `ceil(K/32)` blocks of 17 bytes. The first byte encodes the scale `2^(byte-127)` with 255 reserved for NaN. The next 16 bytes hold E2M1 values, low nibble first. Bit 3 is the sign and the magnitude table is `0, 0.5, 1, 1.5, 2, 3, 4, 6`. Unused final columns are ignored. Use default IEEE rounding with gradual underflow and disable fast math. Extreme scales can overflow FP32. FP64 represents every finite decoded weight exactly.

`Plan<float>` and `Plan<BFloat16>` compute and return gradients in FP32. BF16 conversion rounds to nearest with ties to even. Gradients refer to the widened adapter values. `Plan<double>` is the FP64 scalar reference. Automatic dispatch selects AVX2 with FMA when available. Use `Backend::scalar` for the FP32 reference or configure with `-DQLORA_ENABLE_AVX2=OFF` for a portable-only build. Both FP32 paths use the same eight-lane FMA order and reduction tree.

For sample vectors `x[K]` and `dy[N]`, let `g = alpha/r`, `z = A x` and `v = B^T dy`. Forward writes `y = W x + g B z`. Backward independently recomputes `z` and overwrites the following outputs.

| Output | Shape | Value |
| --- | --- | --- |
| dA | r × K | Sum of g v xᵀ over the batch |
| dB | N × r | Sum of g dy zᵀ over the batch |
| dx | batch × K | Wᵀ dy + g Aᵀ v per sample |

Use `A[r,K]`, `B[N,r]`, `x[batch,K]` and `y,dy[batch,N]`. Dimensions must be positive and alpha finite. Tensor spans require exact sizes. Writable spans and the used workspace must be disjoint from all other active buffers. Invalid arguments, including forced unavailable AVX2, throw `std::invalid_argument`. Size overflow throws `std::overflow_error`. Share immutable plans across threads with separate outputs and scratch.

## Memory and verification

Each pass decodes one block at a time for up to eight samples. No dense base or base gradient is allocated. Valid calls use caller storage and fixed-size locals. `plan.memory()` reports tensor bytes. `workspace.peak_bytes()` tracks the largest prefix used across calls. Forward uses `batch*r` compute elements and backward uses `2*batch*r`. Activation bytes count x, y, dy and dx resident together, excluding scratch and fixed stack storage.

At N = K = 2048, r = 16 and batch = 8, the frozen base uses 2,228,224 bytes. The 65,536 trainable values occupy 128 KiB in BF16 or 256 KiB in FP32, with 256 KiB of FP32 gradients. A dense FP32 weight and gradient would each use 16 MiB. Adapter storage scales as `r*(N+K)`, a 64-fold reduction in trainable element count here. Activations use 256 KiB and peak scratch uses 1 KiB.

Seven tests cover decoding, independent forward and backward calculations, gradients, bitwise parity, heap allocation counts and bounds. Central differences use an FP64 loss `sum(y*dy)` at the stored values with a step of 1e-4. The maximum elementwise relative error across dA, dB and dx was 1.545e-5 against a 1e-4 limit.

## Benchmark

`qlora_bench` uses seeded FP32 adapters, N = K = 2048, r = alpha = 16 and batches 1 through 8. It checks all four result buffers bitwise against the scalar baseline. Each latency is the median of seven measurements after two warmups. Pair latency is timed directly. Speedup divides scalar pair time by AVX2 pair time.

Throughput counts two FLOPs per multiply-add in the matrix products, including backward recomputation of Ax. Each pair costs `2*batch*(2*N*K + 4*r*K + 3*N*r)` FLOPs. Effective GB/s uses logical payload bytes, counting the packed weights, adapters and x once per pass, plus y, dy and the three gradients once per pair. Cache traffic and scratch accesses are excluded.

Measured on Linux x86-64 with an AMD Ryzen 7 5800X, GCC 13.3 Release, pinned to one logical CPU (`taskset --cpu-list 2 ./build-rel/qlora_bench`). Times are in milliseconds. The scalar column covers both passes using hardware scalar FMA.

| Batch | Forward | Backward | Pair | Scalar | GFLOP/s | GB/s | Speedup | Scratch bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.540 | 0.545 | 1.082 | 7.692 | 15.92 | 4.88 | 7.11x | 128 |
| 2 | 0.599 | 0.678 | 1.281 | 9.646 | 26.91 | 4.16 | 7.53x | 256 |
| 3 | 0.645 | 0.854 | 1.499 | 10.621 | 34.50 | 3.58 | 7.09x | 384 |
| 4 | 0.694 | 0.908 | 1.602 | 14.324 | 43.02 | 3.37 | 8.94x | 512 |
| 5 | 0.792 | 1.083 | 1.875 | 15.367 | 45.95 | 2.90 | 8.19x | 640 |
| 6 | 0.890 | 1.982 | 2.873 | 18.225 | 35.99 | 1.91 | 6.34x | 768 |
| 7 | 1.007 | 2.569 | 3.575 | 21.465 | 33.75 | 1.55 | 6.00x | 896 |
| 8 | 1.201 | 2.602 | 3.814 | 28.178 | 36.16 | 1.46 | 7.39x | 1024 |
