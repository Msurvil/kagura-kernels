# sm86-mxfp8-wo-grouped-gemv

MIT-licensed C++20 CPU reference and optional CUDA kernels for grouped output projection during decode. The default shape uses `M=1..8`, `N=5120` and **4096 total input channels** split into two groups of 2048. Each group can have a different positive multiple of 32 channels.

```text
Y = (X_a W_a^T + X_b W_b^T) + R
```

## Build and test

Requires CMake 3.25+ and a C++20 compiler. CUDA builds use NVCC 12+ and the CUDA runtime. There are no third-party library dependencies. The commands use this workspace's build semaphore. On a standalone machine without it, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_cpu
```

CMake detects CUDA by default. When enabled, CTest runs the CUDA suite and `bench_cuda`. Use `oss-build-slot ctest --test-dir build-rel -j1 -V -R cuda_benchmark` to see timing output. Runtime checks skip with exit code 77 without a compatible driver and device. With `cuobjdump`, CTest also inspects the compiled kernels offline. For GCC/Clang sanitizer testing, configure a second build with `-DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`.

## Interface

Link the CMake target `mxfp8`. All arrays are contiguous and row-major. The caller owns their storage.

| Field | Type | Shape |
|---|---|---|
| Each group's weights | E4M3fn bytes | N × K_group |
| Each group's scales | E8M0 bytes | N × (K_group / 32) |
| Each group's x | FP32 | M × K_group |
| Residual and output | FP32 | M × N each |
| Unfused workspace | FP32 | 2 × M × N |

```cpp
#include <mxfp8/gemv.hpp>

bool decode(int m, mxfp8::Group wo_a, mxfp8::Group wo_b,
            const float* residual, float* y) {
    mxfp8::Problem p{{m, 5120, 2048, 2048}, wo_a, wo_b, residual, y};
    return mxfp8::fused_cpu(p);
}
```

- A `Group` holds pointers in `{weights, scales, x}` order. `y` may equal `residual`. Other writable ranges must be disjoint. Invalid shapes, null pointers, invalid alignment and conflicting output ranges fail before computation. Callers must supply the indicated buffer sizes.
- For CUDA, include `<mxfp8/cuda.hpp>`, use device-accessible pointers and align weights and x to 16 bytes. Call `mxfp8::check_cuda_resources()` once outside capture. It requires `cudaFuncGetAttributes` to report zero local bytes for every kernel. `mxfp8::fused_cuda(p, stream)` enqueues one kernel. Check its returned `cudaError_t` and keep buffers alive until stream completion, including graph replays.
- The baseline calls `unfused_cpu(p, scratch, count)` or `unfused_cuda(p, scratch, count, stream)` with `count = workspace_floats(p.shape)` floats. It writes both projections separately, then adds them and the residual. Neither CUDA path allocates or synchronizes.

## Numerical contract

A warp handles one output channel for all M tokens. Each lane reads 16 packed weights with a coalesced `uint4` load and advances by 512 columns. Neighboring lanes share a scale. Branchless bit operations decode signed E4M3fn zeros and subnormals, finite values up to ±448, and NaNs. E8M0 code 0 is 2⁻¹²⁷ and 255 is NaN.

The CPU mirrors FP32 weight scaling, per-lane FMA order and shuffle reductions at offsets 16, 8, 4, 2, 1. Both implementations round the group sum before adding the residual. Use round-to-nearest with gradual underflow and fast math disabled. Tests compare bit patterns, treating NaNs as equivalent. Coverage includes every byte pair, uneven splits, cancellation, in-place residuals and a host C++ allocation audit. CUDA tests also capture and replay both paths.

## Measurements

Single-thread CPU oracle on an AMD Ryzen 7 5800X VM, GCC 13.3 Release, default split and N. Each latency is the median of five calls after a parity check, alternating which path runs first. Speedup is unfused time divided by fused time.

| M | Fused ms | Unfused ms | Speedup | Fused GB/s | Unfused GB/s |
|--:|--:|--:|--:|--:|--:|
| 1 | 69.81 | 76.49 | 1.096× | 0.311 | 0.285 |
| 2 | 113.54 | 109.61 | 0.965× | 0.191 | 0.200 |
| 3 | 153.01 | 151.21 | 0.988× | 0.142 | 0.146 |
| 4 | 193.50 | 191.40 | 0.989× | 0.113 | 0.116 |
| 5 | 245.32 | 227.63 | 0.928× | 0.089 | 0.098 |
| 6 | 263.34 | 269.09 | 1.022× | 0.083 | 0.083 |
| 7 | 325.04 | 317.20 | 0.976× | 0.068 | 0.071 |
| 8 | 365.57 | 343.02 | 0.938× | 0.060 | 0.066 |

Fusion showed no consistent CPU speedup. Effective GB/s counts weights, scales, inputs, residual and output once, plus two temporary writes and reads for the baseline. It measures logical traffic and excludes setup.

NVCC 12.8 produced 17 sm_86 kernels with zero local memory, stack or spills. This host had no NVIDIA device, so GPU parity, graph replay and timing remain unverified. The CUDA benchmark uses events on one stream, 10 warmups and the median of five 20-call batches per path, excluding transfers.
