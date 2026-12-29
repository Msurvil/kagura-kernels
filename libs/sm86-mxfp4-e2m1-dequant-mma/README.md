# sm86-mxfp4-e2m1-dequant-mma

This MIT-licensed project implements the OCP MXFP4 block format and reference
math in portable C++20. A block is exactly 17 bytes, consisting of an E8M0
scale byte and 32 packed E2M1 values. The CUDA target is compiled for
`sm_86` when `nvcc` is installed. It provides a warp-shuffle GEMV for decode
shapes and an Ampere WMMA `m16n8k16` prefill kernel that consumes the native
packed blocks directly. The WMMA path lowers to Ampere `mma.sync` instructions.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
./build/mxfp4_benchmark
```

`check_language(CUDA)` keeps the CPU-only build complete when `nvcc` is absent.
When CUDA is present, the build adds `mxfp4_cuda`, parity tests, and the GPU
benchmark. Device pointers passed to `launch_gemv` and `launch_prefill` must be
allocated by CUDA. The stream argument is an opaque `cudaStream_t` pointer, so
the public header remains usable by host-only applications.

The CUDA header also exposes direct FP16 and BF16-bit dequantization launches.
The kernels use register fragments and shared tiles, with ptxas verbosity
enabled by CMake so local-memory use can be checked in the build log. The
intended report for the hot kernels is `lmem=0`.

