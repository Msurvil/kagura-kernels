# sm86-mxfp8-shared-swiglu-cta

MIT-licensed C++20 and optional CUDA for a shared feed-forward expert. For
`M = 1..8`, `H = 5120`, `I = 1536`, it computes
`Y = (SiLU(X Gᵀ) ⊙ (X Uᵀ)) Dᵀ`. Inputs and outputs are FP32. Each weight
is an OCP E4M3fn byte times an E8M0 scale shared by 32 reduction columns.
No third-party libraries are required.

## Build and test

Use CMake 3.24+ and a C++20 compiler. CMake detects NVCC and builds for
`sm_86` by default. Use `-DENABLE_CUDA=OFF` for a CPU-only build. The
`oss-build-slot` prefix is a local build semaphore. Omit it outside this
workspace if unavailable.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/cpu_bench
# With CUDA and a compatible device
./build-rel/gpu_bench
```

On multi-config generators, executables are in the `Release` subdirectory.
For GCC or Clang sanitizers use a separate build directory with
`-DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`.

## Calling the library

Link `mxfp8` and include [swiglu.hpp](include/mxfp8/swiglu.hpp). For CUDA
link `mxfp8_cuda` and include [cuda.hpp](include/mxfp8/cuda.hpp). Supply
contiguous, caller-owned spans with exactly these physical shapes.

| Buffer | Type | Row-major shape |
|---|---|---|
| Input, output | float | [M,H] each |
| Gate, up values | uint8_t | [I,H] each |
| Gate, up exponents | uint8_t | [I,H/32] each |
| Down values | uint8_t | [I/16,H,16] |
| Down exponents | uint8_t | [I/32,H] |
| Two-pass workspace | float | [M,I] |

Use `down_index(h,i)` and `down_scale_index(h,i)` to pack logical down
matrix entry `[h,i]` and its scale. E8M0 byte 0 denotes 2⁻¹²⁷, byte 255
denotes NaN. E4M3fn supports signed zero, subnormals, finite magnitudes
through 448 and NaN. Choose scales and inputs that keep FP32 arithmetic in range.

```cpp
// x, y and workspace are float spans. gate, up and down are mxfp8::Matrix views.
mxfp8::Problem p{m, x, {gate, up, down}, y};
bool ok = mxfp8::fused(p);
bool baseline_ok = mxfp8::two_pass(p, workspace);
```

`reference(p)` uses FP64 accumulation and activation, then rounds the output
to FP32. All writable spans must be disjoint from other buffers. Invalid
sizes or overlaps return false on CPU and `cudaErrorInvalidValue` on CUDA.

Use device spans for `mxfp8::gpu::fused(p, stream)` and
`mxfp8::gpu::two_pass(p, workspace, stream)`. Align input and weight values
to 16 bytes. Check `mxfp8::gpu::check_local_memory()` on the selected device
before capture. It checks `cudaFuncGetAttributes` for all 24 specializations
and rejects nonzero `localSizeBytes`. Check launch status and keep buffers
alive through stream completion and graph replays.

Each fused call enqueues an output clear and one kernel. Each of 96 CTAs
uses 16 warps, coalesced `uint4` weight loads and a shared FP32 tile of
`M × 16` SwiGLU activations (64–512 bytes). The CTA consumes that tile
directly and atomically adds its down projection to the final output.
Addition order can affect low bits. The two-pass baseline materializes
`M × 1536` FP32 activations and reduces down projections within CTAs.
Neither launch path allocates or synchronizes.

## Verification and measurements

GCC 13.3 Release and Clang 18.1 ASan/UBSan passed all 10 CPU tests,
including the C++ allocation audit. For seeded dense data across M=1–8
both CPU paths had minimum per-token cosine **0.999999999998** and maximum
relative L2 error **2.12e-6** against the oracle. Tests require cosine
above 0.9999 and relative L2 below 0.0002.

Measured on a Linux VM reporting AMD Ryzen 7 5800X, GCC 13.3 Release,
one pinned thread, one warmup and median of seven alternating samples
per path. Speedup is two-pass time divided by fused time. Effective GB/s
counts the 24,330,240 packed weight and scale bytes once per call.
It excludes inputs, outputs, workspace and cache effects from the byte count.

| M | Fused µs | Two-pass µs | Fused GB/s | Two-pass GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 13815.44 | 13671.43 | 1.761 | 1.780 | 0.990× |
| 2 | 15620.22 | 13822.65 | 1.558 | 1.760 | 0.885× |
| 3 | 16815.60 | 18030.69 | 1.447 | 1.349 | 1.072× |
| 4 | 14962.01 | 18927.86 | 1.626 | 1.285 | 1.265× |
| 5 | 18461.86 | 17888.54 | 1.318 | 1.360 | 0.969× |
| 6 | 21116.59 | 21817.23 | 1.152 | 1.115 | 1.033× |
| 7 | 24964.89 | 25684.33 | 0.975 | 0.947 | 1.029× |
| 8 | 25974.85 | 26175.96 | 0.937 | 0.929 | 1.008× |

NVCC 12.6.85 compiled all 24 kernels for `sm_86`. PTXAS reported zero
stack and spills, and `cuobjdump` reported zero local bytes for every kernel.
The build host had no usable NVIDIA device or driver. GPU latency, bandwidth,
device parity, runtime attributes and graph replay remain unverified here.
CTest runs those checks and a short benchmark on compatible hardware, with
exit 77 for unavailable hardware. The full GPU benchmark uses CUDA events,
five warmups per path and seven batches of 100 calls per M, including the
fused output clear and excluding host transfers.
