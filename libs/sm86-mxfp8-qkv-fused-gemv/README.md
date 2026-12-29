# sm86-mxfp8-qkv-fused-gemv

MIT-licensed C++20 FP32 reference and optional CUDA decode kernel for Ampere
`sm_86`. A single launch projects 1–8 tokens into Q, K and V. The comparison
path launches the same kernel three times on disjoint row ranges. Neither
path needs a workspace or an external math library.

## Build and run

Use CMake 3.25+, a C++20 compiler and optionally an NVCC toolkit with C++20
support. The commands use the workspace's `oss-build-slot` semaphore. Outside
this workspace, omit that prefix if unavailable.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure -V
./build-rel/cpu_bench
```

CUDA detection defaults on. Set `-DENABLE_CUDA=OFF` for CPU only, or put
`nvcc` on PATH before configuring a fresh build. With CUDA, CTest runs
`gpu_tests` and `gpu_bench`. Both return skip code 77 if the driver or
a compatible device is unavailable. Argument validation runs offline, as
does the cubin resource check when `cuobjdump` is installed. With a
multi-configuration generator, executables live under `Release/`.

## Buffer contract

Link `mxqkv` for the CPU API or `mxqkv_cuda` for both. All buffers are
contiguous row-major spans owned by the caller. Each output must be
disjoint from all other buffers.

| `mxqkv::Gemv` field | Type | Shape |
|---|---|---|
| `values` | E4M3fn bytes | 6144 × 5120, stacked Q then K then V |
| `scales` | E8M0 bytes | 6144 × 160, one per 32 adjacent weights |
| `x` | float | M × 5120 |
| `q` | float | M × 4096 |
| `key`, `v` | float | M × 1024 each |

For row `r`, column `j`, the FP32 weight is
`e4m3fn(values[r*5120+j]) * e8m0(scales[r*160+j/32])`.
E4M3fn preserves signed zero, subnormals and ±448. Codes 0x7f and 0xff
are NaNs. E8M0 codes 0–254 represent powers of two from 2⁻¹²⁷ to 2¹²⁷,
and 255 is NaN. Keep gradual underflow enabled for the bit decoder.

```cpp
#include <mxqkv/mxqkv.hpp>

bool project_host(int m, std::span<const std::uint8_t> values,
                  std::span<const std::uint8_t> scales, std::span<const float> x,
                  std::span<float> q, std::span<float> key, std::span<float> v) {
    return mxqkv::reference({m, values, scales, x, q, key, v});
}
```

For CUDA, include `<mxqkv/cuda.hpp>` and use device spans with 16-byte
aligned `values` and `x`. Call `mxqkv::check_kernels()` once on the selected
device before capture. It checks `cudaFuncGetAttributes` for zero local
memory on every M. Check the returned `cudaError_t` from this call and
from `mxqkv::launch_fused(problem, stream)` or `mxqkv::launch_separate(problem, stream)`.
The launchers enqueue only kernels. Keep storage alive until stream completion
and across graph replays. See [the capture test](tests/gpu.cpp) for an example.

Each warp owns one row. Lanes load consecutive 16-byte `uint4` chunks,
with adjacent lanes sharing an E8M0 scale. Branchless bit operations decode
weights once for all M tokens. FP32 FMAs and warp shuffles produce each dot
product. The host oracle uses an independent lookup table and serial FP32 sums.

## Measurements and checks

Linux x86-64 VM, Ryzen 7 5800X, GCC 13.3 Release, one CPU thread. Latency
is the median of seven reference calls after one warm-up. Cosine is the
minimum over every token and projection for a separate CPU simulation of
the warp arithmetic against the oracle.

| M | CPU reference ms | Logical GB/s | GFLOP/s | CPU model cosine |
|---:|---:|---:|---:|---:|
| 1 | 29.038 | 1.119 | 2.167 | 0.99999999999921 |
| 4 | 88.463 | 0.369 | 2.845 | 0.99999999999908 |
| 5 | 107.328 | 0.304 | 2.931 | 0.99999999999908 |
| 8 | 165.896 | 0.198 | 3.034 | 0.99999999999908 |

NVCC 12.8.93 emitted eight `sm_86` kernels using 38–62 registers per thread,
zero local and stack bytes, and zero spills. All 12 CPU tests passed in
Release and with Clang 18 ASan/UBSan, including all 65,536 code pairs and
a C++ heap allocation audit. Both offline CUDA checks passed.

**GPU measurements are unavailable on this host.** The CUDA runtime reported
an insufficient driver, so device parity, graph replay and timing were skipped.
On a compatible GPU, the suite requires cosine > 0.9999 and relative L2
error < 0.0001 for each token and projection at every M. It checks equal
fused and separate outputs, then captures and replays one versus three kernel
nodes with changed inputs at M = 5.

`gpu_bench` reports microseconds, logical GB/s and separate/fused time ratio
at M = 1, 4, 5 and 8. CUDA events time seven alternating batches of 100 calls
after ten warm-ups per mode. The median excludes transfers. Logical bandwidth
counts both weight planes, input and outputs once per call. GFLOP/s counts
two operations per multiply-add.
