# sm86-mxfp4-iq1s-dual-moe-cta

One CUDA launch computes routed expert GEMVs from packed MXFP4 and IQ1_S
matrices. The standalone C++20 library includes a double-accumulating CPU
oracle and a packed FP32 implementation. MIT licensed, with IQ1_S data
attribution in [NOTICE](NOTICE). No third-party runtime or model files are
needed for the CPU path.

## Build and test

Use CMake 3.24+ and a C++20 compiler. CUDA defaults on when CMake finds a
CUDA compiler with C++20 support. Use CUDA 12+ for the GPU path. The commands
below use the workspace's `oss-build-slot` semaphore. Outside this workspace
the wrapper can be omitted.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_cpu

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

On a CUDA build, CTest also runs the GPU parity and benchmark executables.
Use `oss-build-slot ctest --test-dir build-rel -j1 -R cuda -V` for their
measurements. Device tests report a skip if no compatible device or driver
is available. When present, `cuobjdump` checks the linked binary offline.

## Calling the library

Link `dual_moe` and include `<dual_moe/gemv.hpp>`. For CUDA, link
`dual_moe_cuda` and include `<dual_moe/cuda.hpp>`. For example, given
two packed matrices and host FP32 buffers, this computes both experts in
one batch using two vectors per route.

```cpp
dual_moe::Shape shape{2, 2, 2, 1};  // M, routes, experts, n_core
dual_moe::Batch batch{shape, mx, iq, x, y};
bool ok = dual_moe::gemv_cpu(batch);
```

- `Projection::up` uses K = 5120, N = 2304. `Projection::down` swaps them.
  Matrices are contiguous row-major [N, K]. Inputs are [routes, M, K] or
  [M, K] with `broadcast=true`. Outputs are disjoint [routes, M, N].
  M ranges from 1 to 8 and routes from 1 to 65535.
- Route r reads `slot = slots[r]`, defaulting to r for a null map.
  Slots below `n_core` select `mx[slot]`. Others select `iq[slot - n_core]`.
  Each bank stores whole matrices back-to-back. Empty banks may be null.
  Explicit out-of-range slots yield zeros. Repeated slots are valid.
- The caller owns all buffers. `reference(batch)` and `gemv_cpu(batch)`
  reject invalid metadata before writing and allocate no heap storage.
  Buffer lengths are the caller's responsibility.
- For CUDA, supply device pointers including the optional slot map. Call
  `check_kernel(attributes)` once outside capture to verify zero local bytes.
  `gemv_cuda(batch, stream)` returns a CUDA status and enqueues one kernel
  without allocation or synchronization. Keep buffers alive until completion.
  Capture freezes the pointer values and shape. The slot map contents can
  change between replays.

## Packed rows and CTA

**MXFP4** uses 17 bytes per 32 weights. Byte 0 is OCP E8M0
(`2^(e-127)` for e = 0..254, NaN for 255). The remaining 16 bytes hold
signed E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. By default each low
nibble precedes its high nibble. `Packing::split_halves` instead puts
the low nibbles in columns 0..15 and high nibbles in 16..31.

**IQ1_S** uses 50 bytes per 256 weights. A little-endian binary16 scale d
precedes 32 codebook low bytes and eight little-endian 16-bit headers.
Each header describes 32 weights. Bits 0..11 supply four successive 3-bit
index extensions. Bits 12..14 encode s, and bit 15 selects −1/8 when set
or +1/8 otherwise. Each weight is `d * (2*s+1) * (trit + delta)`.

Each 256-thread CTA stages one input vector in padded shared memory.
Eight warps compute eight rows. The slot branch is uniform across the CTA.
A warp reads two MXFP4 blocks or one IQ1_S block per iteration and reduces
with shuffles. Ampere decodes the native storage in software and uses FP32
arithmetic. No expanded weight matrix or routing workspace is needed.

## Verification and measurements

GCC 13.3 Release and Clang 18.1 ASan/UBSan each passed 12 CPU tests on Linux.
The four-route, M = 2 mixed CPU test measured minimum cosine
**0.999999999999989 for MXFP4** and **0.999999999999968 for IQ1_S** against
the oracle across both nibble orders. Every nonzero output vector must meet
cosine ≥ 0.9995 and relative L2 error < 0.0001. Tests also check the entire
codebook, scale encodings, routing edges and zero allocations.

Single-thread packed CPU results on an AMD Ryzen 7 5800X VM, GCC 13.3 Release,
median of seven warmed calls with two distinct routes.

| Projection | M | MXFP4 / IQ1_S routes | Batch ms | Effective GB/s |
|---|---:|---:|---:|---:|
| Up | 1 | 2 / 0 | 29.23 | 0.431 |
| Up | 1 | 0 / 2 | 21.10 | 0.221 |
| Up | 1 | 1 / 1 | 25.10 | 0.344 |
| Down | 1 | 1 / 1 | 24.89 | 0.347 |
| Up | 8 | 1 / 1 | 201.26 | 0.343 |

Effective GB/s counts packed weights plus FP32 input and output once per
logical GEMV, divided by elapsed seconds and 10⁹. Cache hits count toward
this metric. The GPU benchmark uses eight distinct routes and CUDA events,
reporting the median of nine samples of 20 launches after five warmups.
Transfers and setup are excluded.

CUDA 12.8.93 compiled the `sm_86` kernel with **35 registers, zero local
bytes, zero stack and zero spills**. This host had no usable CUDA device.
GPU cosine, runtime attributes, single-node graph replay and effective HBM
bandwidth remain unmeasured here.
