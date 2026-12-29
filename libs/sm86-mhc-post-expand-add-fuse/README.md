# sm86-mhc-post-expand-add-fuse

C++20 and optional CUDA for four-stream BF16 Hyper-Connection writeback.
The `sm_86` kernel combines routed and shared experts, expands the sum and
adds the residual in one pass. It handles **M = 1–8 tokens, H = 5120**.
MIT licensed, with no third-party libraries beyond the optional CUDA toolkit.

## Numerical contract

All views are contiguous and row-major. Residual and output are BF16
`[M,4,H]`, routed and shared are BF16 `[M,H]`, post weights are FP32
`[M,4]`, and the optional FP32 mixing matrix is `[M,output stream,input stream]`.

For each token and hidden position, let `B` round FP32 to BF16 with ties
to even, canonicalizing NaNs to `0x7fff`. BF16 operands widen exactly to FP32.

```text
sum         = B(routed + shared)
expanded[s] = B(post[s] * sum)
mixed[s]    = fold i=0..3 from +0.0f using fma(mix[s,i], residual[i], accumulator)
output[s]   = B(mixed[s] + expanded[s])
```

An empty mix view selects `mixed[s] = residual[s]` for pre-mixed inputs.
Use default IEEE round-to-nearest with gradual underflow. Both intermediate
BF16 roundings are observable under cancellation. The fused path keeps
them in registers. The split oracle materializes both in caller-owned scratch.

## Build and test

Use CMake 3.20+ with a C++20 compiler. CUDA detection defaults on and
requires a C++20-capable nvcc. `oss-build-slot` is a local build semaphore.
Omit that prefix on systems without the wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_cpu

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

For multi-configuration generators use `--config Release` when building and
`-C Release` with CTest. The host suite covers conversion boundaries, all shapes,
FMA order, nonfinite inputs, in-place use, invalid spans, guards and a C++
allocation audit. With nvcc, CTest also checks CUDA host conversions and runs
device parity, resource, capture and benchmark tests. The device cases skip with
exit code 77 if no compatible GPU or driver is available. Run
`./build-rel/bench_cuda` directly for the CUDA Graph table.

## Calling the library

Link `mhc` and include `<mhc/post_expand.hpp>`. For example, with caller-owned
vectors or spans of the shapes above, the two host calls are

```cpp
mhc::Operation op{m, residual, routed, shared, post, output, mix};
bool ok = mhc::fused(op);
bool reference_ok = mhc::split(op, {sum_buffer, expanded_buffer});
```

Scratch shapes are `[M,H]` and `[M,4,H]`. Use a separate output when comparing
the calls. Exact output/residual aliasing is supported. All other writable
ranges must be disjoint. Invalid shapes or overlap return `false` on CPU or
`cudaErrorInvalidValue` on CUDA before writing.

Link `mhc_cuda` and include `<mhc/cuda.hpp>` for CUDA. Check
`mhc::check_local_memory()` once per device before capture. Pass device spans
to `mhc::launch_fused(op, stream)` or `mhc::launch_split(op, scratch, stream)`
and check the returned `cudaError_t`. Launches are asynchronous, with no
allocation or synchronization. Keep buffers live through all graph replays
and check stream completion for execution errors.

## Measured results

**CPU, 40 layers** on an AMD Ryzen 7 5800X, Linux x86-64, GCC 13.3 Release,
one thread. Each time is the median of seven warm runs in microseconds.
The two paths alternated measurement order and matched bit for bit for every M.

| M | Split µs | Fused µs | Speedup | Split GB/s | Fused GB/s |
|--:|---------:|---------:|--------:|-----------:|-----------:|
| 1 | 6474.43 | 6261.66 | 1.034x | 1.27 | 0.65 |
| 2 | 13293.85 | 12890.04 | 1.031x | 1.23 | 0.64 |
| 3 | 19589.90 | 18951.43 | 1.034x | 1.25 | 0.65 |
| 4 | 26104.65 | 25412.35 | 1.027x | 1.26 | 0.64 |
| 5 | 32565.64 | 31484.41 | 1.034x | 1.26 | 0.65 |
| 6 | 39125.82 | 37870.07 | 1.033x | 1.26 | 0.65 |
| 7 | 45593.92 | 44084.93 | 1.034x | 1.26 | 0.65 |
| 8 | 54044.78 | 50467.41 | 1.071x | 1.21 | 0.65 |

Bandwidth counts logical BF16 bytes, excluding weights and cache effects.
Per token and hidden position the split stages transfer 3 + 5 + 12 BF16
values. One fused thread reads six and writes four, halving traffic from
40 to 20 bytes. Blocks have 64 threads with adjacent lanes on adjacent
hidden positions.

**CUDA Graph timing is unmeasured here** because the build host had no
usable NVIDIA GPU or driver. CUDA 12.8.93 compiled the fused kernel to
40 registers per thread. `cuobjdump` reported zero local and stack bytes
for all four kernels. The build rejects spills and local-memory use.
On hardware, `cudaFuncGetAttributes` checks `localSizeBytes == 0`.

The GPU benchmark captures 40 dependent layers with distinct expert data
and alternating residual buffers. It verifies 120 split versus 40 fused
kernel nodes and compares the final bits with the CPU oracle. CUDA events
time nine samples of 100 replays after ten warmups per graph. The reported
speedup divides the median split time by the median fused time. Setup,
capture, transfers and verification are outside the timed interval.
