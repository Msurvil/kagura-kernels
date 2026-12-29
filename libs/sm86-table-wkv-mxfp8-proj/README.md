# sm86-table-wkv-mxfp8-proj

MIT-licensed, dependency-free C++20 WKV projection for 1–8 decode tokens, with an
optional single-launch CUDA implementation targeting `sm_86`. The CPU library
requires only the standard library. The GPU target uses the CUDA toolkit and runtime.

## Operation

WKV is the packed projection matrix. All arrays are contiguous and row-major.
Given FP32 input `X[M,1280]`, logits `L[M,5120]` and residual `R[M,5120]`, the
gate interpolates from the residual to the RMS-normalized projection per token.

```text
W[h,i] = E4M3fn(codes[h,i]) * E8M0(scales[h,i/32])     (integer division)
P[m,h] = sum_i X[m,i] * W[h,i]
A[m]   = 1 / sqrt(sum_h P[m,h]^2 / 5120 + epsilon)
G[m,h] = sigmoid(L[m,h])
Y[m,h] = G[m,h] * (P[m,h] * A[m]) + (1 - G[m,h]) * R[m,h]
```

Codes are 5,120 × 1,280 bytes and scales are 5,120 × 40 bytes. E4M3fn preserves
signed zero and has maximum magnitude 448. Codes `0x7f` and `0xff` are NaNs.
E8M0 codes 0–254 mean 2^(code − 127), including the subnormal scale at zero.
Scale 255 is NaN. FP32 overflow and NaNs propagate through RMS. Output NaNs
are canonicalized. Epsilon must be finite and positive and defaults to 1e-5.

The scalar oracle decodes with `ldexp`. Bitwise comparisons use round-to-nearest
FP32, gradual underflow and explicit FMA. Lane `k` accumulates 16-element packs
`k, k+32, ...` in order, then a descending shuffle tree reduces the 32 sums.
RMS reduces 256 strided sums in eight groups of 32, then reduces the eight results.
A shared range-reduced polynomial evaluates the sigmoid exponential, avoiding
platform-specific math-library rounding. Keep fast math disabled. Tests also
compare against a double-precision calculation with the standard exponential.

## Build and run

Use CMake 3.24+ with GCC, Clang or MSVC and optionally a C++20-capable CUDA 12+
toolkit. CUDA detection defaults on. Pass `-DENABLE_CUDA=OFF` for CPU only.
The `oss-build-slot` prefix is the workspace build semaphore.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/wkv_cpu_bench
./build-rel/wkv_gpu_bench  # CUDA build with a compatible device
```

Link `wkv` and include `<wkv/projection.hpp>`. Construct a request from spans or
contiguous containers whose contents outlive the call.

```cpp
wkv::Request r{m, {codes, scales}, x, logits, residual, output};
auto status = wkv::fused(r);  // wkv::Status::success on completion
```

`wkv::reference(r)` provides the oracle. `wkv::separate(r, scratch)` takes
`wkv::weight_count` floats of scratch (25 MiB). Output and scratch must be
disjoint from each other and all inputs. CPU calls allocate no heap storage.

For CUDA, link `wkv_cuda`, include `<wkv/cuda.hpp>` and use device spans with
16-byte-aligned codes. Check `wkv::gpu::verify_no_local_memory()` before capture.
Initialize one device `unsigned` to zero per independent in-flight operation.
Pass its span to `wkv::gpu::fused(r, counter, stream)`. The kernel resets the
counter for reuse in stream order. Keep all buffers live through execution
and graph replay. Check the returned `cudaError_t` and stream completion.

Each warp projects one output channel for all M tokens using coalesced `uint4`
loads and shared lookup tables. Blocks publish projections into the output
buffer using a device-scope atomic counter. The last block computes RMS and
blends in place. `wkv::gpu::separate(r, scratch, stream)` launches dequantization,
GEMV and gating separately with the same scratch size as the CPU baseline.

## Verification and measurements

GCC 13.3 Release and Clang 18.1 ASan+UBSan passed all 12 CPU tests, including
bitwise parity at every M, all 65,536 MXFP8 pairs and a C++ allocation audit.
CUDA 12.8.93 compiled all 11 kernels. The binary inspection test verified
zero stack and local bytes and 128-bit loads in all eight fused variants.
No CUDA device was available for runtime verification or timing. CTest runs
device attribute checks, exact parity, edge cases, graph capture/replay and
the GPU benchmark when a compatible GPU is present. Missing devices skip
those tests. The graph test checks one fused node and three separate nodes.

**CPU measurements** on an AMD Ryzen 7 5800X VM, Linux, GCC 13.3
`-O3 -DNDEBUG -march=native`, one thread pinned to CPU 0. Median of seven
alternating samples after one warmup per path. Speedup is separate / fused.

| M | Fused µs | Separate µs | Speedup | Fused GB/s | Separate GB/s |
|--:|---------:|------------:|--------:|-----------:|--------------:|
| 1 | 2095.05 | 4066.93 | 1.941× | 3.258 | 1.678 |
| 2 | 4336.16 | 6044.22 | 1.394× | 1.589 | 1.140 |
| 3 | 6334.70 | 8085.54 | 1.276× | 1.098 | 0.861 |
| 4 | 8519.59 | 9762.99 | 1.146× | 0.825 | 0.720 |
| 5 | 10739.96 | 11633.80 | 1.083× | 0.660 | 0.610 |
| 6 | 12702.52 | 13349.38 | 1.051× | 0.563 | 0.536 |
| 7 | 15086.79 | 15504.86 | 1.028× | 0.479 | 0.466 |
| 8 | 17069.06 | 16950.04 | 0.993× | 0.427 | 0.430 |

Both benchmarks report effective bandwidth, counting codes, scales, input,
logits, residual and output once each. Intermediate traffic and cache effects
are excluded. GPU timing uses CUDA events and the median of 15 batches of 25
calls after five warmups, excluding allocation, verification and transfers.
