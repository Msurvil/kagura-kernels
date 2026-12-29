# sm86-q80-dp4a-m5-verify-gemv

MIT-licensed C++20 reference and optional CUDA kernels for Q8_0 decode and speculative verification. No third-party libraries are required. One launch computes row-major `Y[M,N] = X[M,K] × W[N,K]ᵀ` for `1 ≤ M ≤ 8`, `N > 0` and positive `K` divisible by 32.

## Build and test

Use CMake 3.24+ and a C++20 compiler. CUDA detection defaults to on. An available CUDA 12+ `nvcc` builds the `sm_86` kernels, tests and benchmark. Pass `-DENABLE_CUDA=OFF` for a CPU-only build. The commands use this workspace's `oss-build-slot` semaphore. Omit that prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/q80_bench
```

CTest runs the CUDA benchmark automatically in CUDA builds. Run `./build-rel/q80_cuda_bench` directly for the full table. With a multi-configuration generator, look under `build-rel/Release/`. Device tests report a skip when the driver or a compatible GPU is unavailable.

```sh
oss-build-slot cmake -S . -B build-san -DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

## Using the library

Link `q80` for [the CPU API](include/q80/gemv.hpp) or `q80_cuda` for [the CUDA API](include/q80/cuda.hpp). Both operands use consecutive 34-byte `q80::Block` records, each containing an IEEE binary16 scale `d` followed by 32 signed bytes. Element `i` represents `float(d) × qs[i]`. Provide finite scales, `N × (K/32)` weight blocks, `M × (K/32)` activation blocks and a separate `M × N` FP32 output buffer. No row padding is needed.

```cpp
const q80::Shape shape{5, 5120, 5120};
// Host spans, owned by the caller
bool ok = q80::quantize(fp32_activations, x) && q80::reference(shape, w, x, y);
// Device pointers after uploading the same packed data
cudaError_t status = q80::launch(shape, device_w, device_x, device_y,
                                 q80::LoadPolicy::streaming, stream);
```

`quantize` divides each block's absolute maximum by 127, rounds the stored scale to nearest-even binary16 and rounds codes using the original FP32 scale with ties away from zero. Scales rounding to zero produce zero blocks. Invalid sizes, nonfinite values and scales above 65504 return `false`. Discard partial results on failure.

`launch` enqueues one kernel on the supplied stream. Keep buffers valid until completion and check stream errors separately. No scratch storage, allocation, synchronization or attribute query is needed in the launch path. CUDA tests check `cudaFuncGetAttributes` for zero local bytes, capture a single kernel node and replay it with changed inputs for every M and policy.

## Arithmetic and loads

One warp owns an output column. Four lanes compute each signed block dot with two `__dp4a` operations per lane. The M=5 specialization reuses the weight slice across five register accumulators. For 8-byte-aligned inputs and K divisible by 128, four blocks span 136 bytes. Aligned 64-bit loads plus boundary reads recover every byte. Other shapes and offsets use bounded 16-bit reads.

Both policies cache activations. Cached weights use `ld.global.nc`. Streaming weights add `L1::evict_first` and a `createpolicy.fractional.L2::evict_first` policy through `L2::cache_hint`. These are separate hardware hints.

The reference computes exact integer-valued dots in FP32. Each block contributes `round32(dot × round32(dW × dX))`. Group `(block_index / 4) % 8` accumulates contributions in increasing block order. The final tree adds groups at offsets 4, 2 and 1. Use round-to-nearest and disable contraction and reassociation. Bitwise parity applies to this reduction of packed inputs. A serial sum or unquantized FP32 inputs can give different results.

## Measurements at K = N = 5120

Single-thread CPU reference on a virtualized Ryzen 7 5800X, Linux x86-64, GCC 13.3 Release. Each value is the median of five calls after one warmup. Effective weight bandwidth counts the 27,852,800-byte weight matrix once per call, regardless of M or cache reuse.

| M | CPU ms | Effective GB/s |
|---:|---:|---:|
| 1 | 26.788 | 1.040 |
| 2 | 39.926 | 0.698 |
| 3 | 60.409 | 0.461 |
| 4 | 80.433 | 0.346 |
| 5 | 99.945 | 0.279 |
| 6 | 125.680 | 0.222 |
| 7 | 140.073 | 0.199 |
| 8 | 160.068 | 0.174 |

CUDA 12.8.93 compiled all 16 `sm_86` kernels with zero stack, spill and local bytes. `cuobjdump` reported 84 registers for cached M=5 and 88 for streaming M=5. This host had no NVIDIA device, so GPU parity, graph replay and cached versus streaming timings remain unmeasured here.

The GPU benchmark checks exact output bits for both policies, warms each with 10 launches, then alternates their order across seven batches of 100 launches. It reports median CUDA-event time per launch, effective weight GB/s and the cached/streaming time ratio. Transfers and packing are outside the timed region.
