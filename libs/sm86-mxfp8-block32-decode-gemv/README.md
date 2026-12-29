# sm86-mxfp8-block32-decode-gemv

MIT-licensed C++20 OCP MXFP8 codec, FP32 reference GEMV and optional Ampere
CUDA kernels. No third-party libraries are required. The target workload is
`K=5120`, `N=5120,6144,1536` and `M=1,2,4,5,8`. All positive N and positive
multiples of 32 for K are supported.

## Build and test

Use CMake 3.24+ and a C++20 compiler. With CUDA Toolkit 12+ and a compatible
host compiler, CMake also builds the `sm_86` backend. Set
`-DMXFP8_GEMV_ENABLE_CUDA=OFF` to select the host build explicitly.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_mxfp8_decode_cpu
./build/bench_mxfp8_decode_cuda
```

Visual Studio places the executables in `build/Release`. The CUDA benchmark
is built only with CUDA. GPU tests and the CUDA benchmark return 77 when a
compatible device or driver is unavailable. CTest marks those tests skipped.

For host ASan and UBSan with GCC or Clang, use a separate build directory.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DMXFP8_GEMV_SANITIZE=ON -DMXFP8_GEMV_ENABLE_CUDA=OFF
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

## Data and API

Link `mxfp8` for [host operations](include/mxfp8/mxfp8.hpp) or
`mxfp8_cuda` for both host operations and the [CUDA API](include/mxfp8/cuda.hpp).
All buffers are caller-owned, contiguous and row-major.

| Buffer | Type | Shape |
| --- | --- | --- |
| Weight codes | E4M3fn bytes | N × K |
| Shared scales | E8M0 bytes | N × (K / 32) |
| Input X | FP32 | M × K |
| Output Y and optional residual R | FP32 | M × N |

The two planes use 33 bytes per block. Weight `i` decodes as
`decode_e4m3fn(codes[i]) * decode_e8m0(scales[i/32])`. E8M0 codes 0–254
denote `2^(code-127)`, including `2^-127`. Code 255 denotes NaN.
E4M3fn preserves signed zero, has a minimum positive value of `2^-9`, and
reserves both sign variants of magnitude 127 for NaN.

`quantize` chooses the shared exponent `floor(log2(max_abs)) - 8`, clamped
to the E8M0 range. Zero blocks use scale code 0. Any nonfinite input marks
its block NaN. Scalar E4M3fn encoding rounds to nearest with ties to even
and saturates at ±448. Keep IEEE subnormal handling enabled.

```cpp
// Host spans or vectors with the exact extents above.
mxfp8::Shape shape{5, 1536, 5120};
mxfp8::quantize(weights, codes, scales);
mxfp8::gemv_reference(shape, codes, scales, x, y, residual);

// After uploading to device buffers, enqueue on the caller's stream.
cudaError_t status = mxfp8::launch(shape, d_codes, d_scales, d_x, d_y,
                                   d_residual, stream);
```

The operation is `Y = X Wᵀ + R`. Omit the host residual or pass a null
device residual for plain GEMV. R can alias Y exactly. Keep other buffers
disjoint and align device codes and X to 16 bytes. Invalid host extents
throw `std::invalid_argument`. Check the CUDA return value and keep device
buffers alive until stream completion.

## Kernel and measurements

Each warp processes one row. Two coalesced `uint4` loads per lane and a
neighbor exchange assemble 32 weights per thread. Eight warps share a
padded input tile. Each thread unpacks weights in registers, reuses them
across M FP32 accumulators and reduces with warp shuffles. A launch enqueues
one kernel with no allocation or synchronization and supports graph capture.

The build treats local memory and spill warnings as errors. When available,
`cuobjdump` checks the compiled image in CTest. On device,
`query_kernel_local_bytes(m, bytes)` checks kernel attributes outside
capture. Parity tests require cosine similarity above 0.9999 and maximum
absolute error below 0.0002 on the supplied finite test inputs.

The GPU benchmark uses CUDA events after 20 warmups and reports the median
of seven 100-launch batches. Effective GB/s counts both weight planes, X
and Y once per call. Peak uses twice the device memory clock times the bus
width in bytes. Caching can affect the reported percentage. Uploads and
CPU verification are outside the timed region.
