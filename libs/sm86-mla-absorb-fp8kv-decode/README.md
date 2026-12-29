# sm86-mla-absorb-fp8kv-decode

MIT-licensed C++20 reference and optional CUDA kernels for single-cache MLA
decode on Ampere sm_86. The CPU library uses only the standard library. The GPU
path uses the CUDA runtime and software E4M3fn decoding.

## Build and check

Use CMake 3.22+ and a C++20 compiler. CUDA detection is automatic. Set
`-DMLA_FP8_ENABLE_CUDA=OFF` for a host-only build.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --config Release -j1
ctest --test-dir build/release -C Release -j1 --output-on-failure
./build/release/mla_cpu_bench
# When built with CUDA and a compatible GPU
./build/release/mla_cuda_bench

# GCC or Clang
cmake -S . -B build/sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DMLA_FP8_ENABLE_CUDA=OFF -DMLA_FP8_SANITIZE=ON
cmake --build build/sanitize -j1
ctest --test-dir build/sanitize -j1 --output-on-failure
```

Link `mla_fp8` and include [mla.hpp](include/mla_fp8/mla.hpp) for the host API.
Link `mla_fp8_cuda` and include [cuda.hpp](include/mla_fp8/cuda.hpp) for GPU
launches. The CUDA translation unit uses C++17 for toolkit compatibility.
CUDA tests skip with exit code 77 when no compatible device or driver is found.

## Decode contract

All tensors are contiguous and row-major. Each of M query rows (1–8) has
1–128 heads. They share T cache tokens (1–65,536). Supply already-rotated
RoPE inputs and a positive finite attention scale. For each row and head,

```text
q_abs      = transpose(W_key) * q_nope
score[t]   = scale * (dot(q_abs, c_kv[t]) + dot(q_rope, k_pe[t]))
latent     = sum_t softmax(score)[t] * c_kv[t]
value      = W_value * latent
```

The caller owns all buffers. Use independent input, output and scratch storage.

- `pack_kv` takes finite FP32 `c_kv[T,512]` and `k_pe[T,64]`. Each gets
  one byte per element and independent FP32 scales per token and channel
  block. Use block size 512 for one scale per tensor per token, or 32, 64,
  128 or 256 for smaller blocks. Allocate `T * max(1, width / block_size)`
  scales per tensor. The scale is the block's absolute maximum divided by
  448, or 1 for zero blocks. Encoding rounds ties to even and saturates overflow.
- `Metadata{T,0}` attends densely. For `Metadata{T,K}`, pass an indexer's
  int32 list `[M,K]` with K up to 2,048. Lists are shared across heads.
  Out-of-range entries including -1 padding are ignored. Repeated tokens
  count repeatedly. Fully masked rows produce zero.
- `explicit_fp32` projects each key and value before attention. For absorbed
  decode, use `absorb_queries` or supply `q_abs[M,heads,512]` directly.
  `absorbed_fp32`, `split_fp32`, `split_fp8` and CUDA `launch` return latent
  outputs of that shape. Apply `project_values` for the final value projection.
- Choose 1–1,024 splits. Allocate `workspace_floats(plan)` floats once.
  Stage 1 stores an unnormalized output, maximum and exponential sum per
  split. Stage 2 rescales each numerator and sum by `exp(split_max - global_max)`
  before normalization. Empty splits have zero mass.

```cpp
// In namespace mla_fp8, with preallocated host buffers and a packed KV view.
Plan plan{1, 16, 128, 128, 0.07216878f};
Metadata meta{4096, 2048};
auto scratch = partition(plan, workspace);
split_fp8(plan, meta, query, packed, indices, scratch, latent);
```

For CUDA, pass device buffers and a device pointer to `Metadata`. The two
launches allocate nothing and use the supplied stream. Keep the plan and
addresses fixed during graph replay. Update metadata and indices in stream
order within allocated capacities. A warp handles one head and split, with
16 latent channels per lane. NVCC reports resource use and treats local
memory and spill warnings as errors. `cuda.resources` checks local bytes at runtime.

## Measurements

Both benchmarks use M=1, 16 heads, 128 splits and 128-channel blocks at
4K, 16K and 64K, dense and top-2,048. Packing and transfers are outside the
timed region. CPU reports the median of three runs. GPU reports the median
of seven batches of 50 decodes using CUDA events. Effective bandwidth counts
each selected KV row and its scales once. GPU utilization divides that rate
by theoretical device memory bandwidth (GDDR6X on RTX 3090). Cache hits,
repeated reads across heads and workspace traffic make physical DRAM traffic
different from this estimate.

Tests compare against the original FP32 cache and separately against unpacked
FP8. The 0.02 maximum absolute error threshold applies to the seeded fixtures.
Quantization error depends on the input range and attention distribution.
