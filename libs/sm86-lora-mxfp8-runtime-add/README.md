# sm86-lora-mxfp8-runtime-add

MIT-licensed C++20 FP32 oracle and optional CUDA runtime for `sm_86`. No third-party libraries are required. For `K = N = 5120`, `1 ≤ M ≤ 8` and `r ∈ {8, 16, 32, 64}`, both paths compute

```
Y = X Wᵀ + scale · (X Aᵀ) Bᵀ
W[n,k] = E4M3FN(weights[n,k]) · E8M0(scales[n,k / 32])
```

All arrays are contiguous and row-major. The base consists of two read-only byte arrays, `weights[N,K]` and `scales[N,160]`. Each scale covers 32 consecutive columns. E8M0 byte 0 means 2⁻¹²⁷ and 255 means NaN. E4M3FN supports signed zero, subnormals, finite values through ±448 and both NaN codes. `X[M,K]`, `A[r,K]`, `B[N,r]`, `Y[M,N]` and the multiplier are FP32. B's row stride is the active rank.

## Build and test

Use CMake 3.24+ with GCC, Clang or MSVC. CUDA detection defaults on. With a C++20-capable NVCC (tested with 12.8), the same build adds the CUDA library, tests and benchmark. The commands use this workspace's `oss-build-slot` semaphore.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_cpu

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

Sanitizers require GCC or Clang. With Visual Studio, add `--config Release` to the build and `-C Release` to CTest. Run `bench_cuda` directly or use `oss-build-slot ctest --test-dir build-rel -j1 -V -R cuda.benchmark` for GPU timings. CUDA execution tests return skip code 77 without a suitable device or driver.

## API and graph replay

Link `sm86_lora` for [the CPU API](include/sm86_lora/runtime.hpp) or `sm86_lora_cuda` for [both APIs](include/sm86_lora/cuda.hpp). In namespace `sm86_lora`, call `reference({m, x, weights, scales, y}, {a, b, rank, scale})` with host pointers. Invalid arguments return false before writing Y. Use `Adapter{}` to disable LoRA. A finite zero multiplier also bypasses both adapter matrices. A nonzero rank requires both pointers.

On CUDA, provide device addresses for every buffer, one device `Adapter` per layer, and `workspace_elements(m)` device floats (at most 2 KiB) per concurrent invocation. Keep Y and scratch disjoint from each other and all inputs. The caller owns buffer sizing and lifetime. A fixed-grid projection kernel writes `X Aᵀ` to scratch. A second kernel decodes the base once per batch and fuses the B reduction, scaling and add into the only Y store. Neither path repacks weights or allocates in the hot path.

The following excerpt uses a nonblocking stream and a helper `check` that checks CUDA return codes. The graph holds the layer, descriptor and scratch addresses fixed.

```cpp
using namespace sm86_lora;
Layer layer{m, x, weights, scales, y};
check(check_local_memory());  // Once per device, outside capture.
check(set_adapter_async(state, {}, stream));
check(cudaStreamSynchronize(stream));
cudaGraph_t graph{};
cudaGraphExec_t exec{};
check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
check(run_async(layer, state, scratch, stream));
check(cudaStreamEndCapture(stream, &graph));
check(cudaGraphInstantiate(&exec, graph, 0));
check(cudaGraphDestroy(graph));

check(set_adapter_async(state, {a, b, 16, 0.5f}, stream));
check(cudaGraphLaunch(exec, stream));
check(set_adapter_async(state, {}, stream));
check(cudaGraphLaunch(exec, stream));
check(cudaStreamSynchronize(stream));
check(cudaGraphExecDestroy(exec));
```

Order descriptor changes and replays on the same stream or use events. Keep old adapter buffers live through their last use. Changes to rank, pointers, scale or enablement need no recapture. A null state in `run_async` selects a single base-only kernel without scratch. Async calls return validation or launch errors. Check stream completion for execution errors.

## Verification and timings

GCC 13.3 Release and Clang 18 ASan/UBSan each passed 12 CPU tests, including exhaustive codecs, all 32 batch/rank combinations, independent double-precision spot checks and zero allocations. A CPU model of the CUDA reduction order compared 204,800 outputs with the serial oracle. Maximum absolute error was 2.575e-5. The fixture tolerance is `5e-5 + 2e-5 · |reference|`.

NVCC 12.8.93 compiled all ten kernels for `sm_86`. `ptxas` reported zero spills and `cuobjdump` reported zero stack and local bytes. The device preflight calls `cudaFuncGetAttributes` for every kernel and requires `localSizeBytes == 0`. This host had no usable NVIDIA device. Runtime attributes, GPU parity, two-layer graph replay and GPU timings remain unverified.

**CPU oracle, µs/layer** on a virtualized Ryzen 7 5800X, one pinned thread, GCC Release. Each row uses one warmup pair and 15 timed pairs with alternating order. Base and enabled are medians. Overhead is the median of paired differences. MAD is their median absolute deviation. Differences comparable to MAD are noisy.

| M | r | Base | Enabled | Overhead | MAD |
|---:|---:|---:|---:|---:|---:|
| 1 | 8  | 16915.29 | 16897.94 | 49.77 | 67.82 |
| 1 | 16 | 16945.44 | 17007.12 | 53.73 | 40.97 |
| 1 | 32 | 17008.85 | 17134.60 | 109.35 | 129.89 |
| 1 | 64 | 17072.72 | 17300.53 | 250.04 | 229.27 |
| 8 | 8  | 35494.74 | 35908.76 | 559.88 | 514.95 |
| 8 | 16 | 35193.02 | 36476.00 | 1143.66 | 731.89 |
| 8 | 32 | 37141.61 | 38090.14 | 535.86 | 1252.01 |
| 8 | 64 | 36439.89 | 39409.60 | 2879.87 | 5598.70 |

`bench_cuda` uses CUDA events and reports the median of seven samples of 100 graph replays per configuration after five warmups each. It reports enabled overhead against both bare GEMV and the disabled dynamic graph, excluding descriptor updates and setup. Effective GB/s counts 27,033,600 base bytes per layer, independent of cache hits and adapter traffic.
