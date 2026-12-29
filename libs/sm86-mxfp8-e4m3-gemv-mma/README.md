# sm86-mxfp8-e4m3-gemv-mma

MIT-licensed C++20 library with an optional CUDA backend for Ampere `sm_86`.
It consumes OCP MXFP8 weights directly. There are no third-party library
dependencies. CPU code needs a C++20 compiler and CMake 3.22 or newer.
The GPU backend additionally needs a CUDA toolkit supporting `sm_86`.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/mxfp8_bench
# With CUDA and an RTX 3090 or compatible GPU
./build/mxfp8_gpu_bench
```

CMake checks for CUDA by default. Use `-DMXFP8_MMA_ENABLE_CUDA=OFF` for a
host-only build. Multi-config generators place binaries under `build/Release`.
For ASan and UBSan on GCC or Clang, run

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DMXFP8_MMA_ENABLE_CUDA=OFF -DMXFP8_MMA_SANITIZERS=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

## Layout and API

Link `mxfp8::mxfp8` or `mxfp8::cuda` after adding this project with
`add_subdirectory`. All matrix buffers are contiguous, row-major, and
non-overlapping. The operation is **Y[M,N] = X[M,K] × W[N,K]ᵀ**.
Weights use `N * (K / 32)` consecutive blocks, with K a positive multiple
of 32. Each block is 32 E4M3fn bytes in K order followed by one E8M0 byte.
`BFloat16` is a raw 16-bit encoding.

```cpp
#include <mxfp8/mxfp8.hpp>
#include <array>

int main() {
    std::array<float, 32> row{};
    row.fill(0.5f);
    auto w = mxfp8::quantize(row);
    float y{};
    bool ok = mxfp8::reference_gemm(row.data(), &w, &y, 1, 1, 32);
    return ok && y == 8.0f ? 0 : 1;
}
```

- `quantize` selects floor(log₂(amax)) − 8, clamped to the scale range.
  Zero blocks use scale byte 0. NaNs are ignored for amax and infinities
  count as maximal finite inputs. E4M3fn rounds to nearest with ties to
  even, saturates at ±448, and preserves signed zero and signed NaN.
- `dequantize` produces FP32. Scale bytes 0 through 254 mean 2^(byte − 127).
  Byte 255 produces NaNs. `dequantize_bf16` rounds to nearest even,
  including BF16 subnormals, and maps overflow to infinity.
- `reference_gemm` accumulates in FP32. Its BF16 overload rounds weights
  to BF16 before multiplication. The FP32 overload keeps full precision.
  Both accept any positive M and N and return false for invalid arguments.

## CUDA

Include `<mxfp8/cuda.hpp>`. Call `mxfp8::cuda::gemm(x, w, y, m, n, k, stream)`
with device pointers to BF16 activations, packed weights and FP32 output.
Omit `stream` to use the default stream. Calls return `cudaError_t` without
synchronizing or allocating workspace. Check stream completion for execution
errors. BF16 inputs require 16-byte alignment. Packed blocks can start at
any byte. Outputs require natural alignment.

- **M = 1–8** uses four warps per 16 output columns, splitting K and
  reducing within the block. **M = 128** uses 64×64 tiles with shared
  activations and register reuse for dense or shared-expert projections.
  Arbitrary positive N is supported, including partial tiles.
- Each lane decodes eight weights in registers. The packed integer path
  rebiases two normal values at once. The fallback normalizes E4M3
  subnormals and handles exceptional scales. Two
  `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` operations consume
  each 32-element K slice per warp output tile. FP32 reduction order can
  differ from the scalar reference.
- `mxfp8::cuda::dequantize_bf16` takes a block count. `mxfp8::cuda::gemm_bf16` uses the
  same tiling with dense BF16 weights for comparison.

Host tests cover all 65,536 code/scale pairs and audit C++ heap allocations.
GPU tests check exact dequantization, every supported M with exactly
representable dot products, and graph capture and replay with kernel nodes
only. They skip without a compatible device. NVCC treats spill and local
memory warnings as errors. With `cuobjdump`, `cuda_zero_lmem` also checks
stack and local memory in the assembled kernels without requiring a GPU.

Both benchmarks validate outputs and report median latency and effective
weight GB/s (one stored weight matrix per call). MXFP8 uses 33 bytes per
32 weights versus 64 for BF16, saving **48.4375%**. Actual DRAM traffic
depends on cache reuse and load alignment. The CPU benchmark times scalar
references. The GPU benchmark uses CUDA events at N = K = 4096 and excludes
setup and host transfers.
