# sm86-dual-format-lora-fuse

MIT-licensed C++20 reference and optional sm_86 CUDA kernel for a routed MoE
LoRA bypass. No third-party libraries are required. The caller runs the
quantized base projection and supplies its FP32 output.

## Build and test

Use CMake 3.20+ and a C++20 compiler. CUDA detection is on by default.
A compatible CUDA toolkit adds the GPU targets. Without a compatible GPU,
the CUDA tests report a CTest skip.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/dual_lora_bench
# With CUDA
./build/dual_lora_cuda_bench
```

For GCC or Clang sanitizer testing, run

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDUAL_LORA_ENABLE_CUDA=OFF -DDUAL_LORA_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration generators, add `--config Release` to the build and
`-C Release` to CTest. Link `dual_lora` for the [host API](include/dual_lora/dual_lora.hpp)
or `dual_lora_cuda` for [both backends](include/dual_lora/cuda.hpp).

## Data contract

All views are borrowed and contiguous. Lengths and offsets count elements.
Use naturally aligned buffers, keep them alive through completion, and keep
output separate from inputs. Each call uses one rank (16, 32 or 64) and
1–8 tokens. Slots can repeat within a batch.

| Buffer | Row-major layout |
| --- | --- |
| `x` | FP32 [M, 5120] |
| `route_slots` | uint32 [M, 6] |
| A at `a_offset` | **Transposed** [r, 5120] |
| B at `b_offset` | [r, 2304] |
| `out_f32` | FP32 [M, 6, 2304], initialized with routed base outputs |

A and B independently select FP16 or BF16 in `uint16_t` storage, or FP32
in `float` storage. For each token `t` and route `j`, use
`e = route_slots[t,j]`. An active slot computes

```text
tmp[k] = sum_h x[t,h] * A_e[k,h]
out_f32[t,j,i] += alpha_over_r[e] * sum_k tmp[k] * B_e[k,i]
```

Routing weights and the reduction across the six routes remain with the
caller. The IQ2_XXS core occupies IDs below `n_core`. IQ1_S LRU IDs start
at `n_core` in the same table. Bit `id % 32` in `active_words[id / 32]`
controls each slot. A clear bit skips the descriptor and leaves every output
bit intact. With all routes inactive, the adapter pools may be empty.

`accumulate(p)` uses FP32 and `oracle(p)` uses FP64 with one final FP32 cast.
Both validate all routed entries before writing and use stack scratch only.
The CUDA call `launch(p, stream, faults)` takes device addresses, validates
the layout synchronously and skips invalid device rows. An optional
caller-cleared device word accumulates route, offset and scale errors.

## Graph replay and performance

Capture one `launch` on a non-default stream. Keep the shape, types, buffer
addresses and capacities fixed. Before replay, update adapter contents,
offsets, scales, mask words or routes **in place** on the same stream, or
order updates with events. Finish prior reads before reusing an LRU slot.
[The replay test](tests/cuda.cpp) changes mappings without reinstantiation.

One CTA owns a route or a disjoint tile of it. Small batches repeat the
shrink across tiles for parallelism. Each CTA uses at most 256 bytes of
shared memory for the FP32 rank vector, with no global intermediate.
NVCC prints resource usage and treats local-memory and spill warnings as
errors. CUDA tests check exact dyadic outputs and require max absolute
error below `1e-3` on bounded randomized inputs across all nine A/B pairs.

The GPU benchmark prefers an RTX 3090 and reports the actual device.
CUDA events time 15 batches of 200 warm graph replays, excluding setup and
copies. The target is under 15 µs per layer for M=1 with six active routes,
FP16 A/B and rank 16 or 32. The benchmark also covers rank 64, M=8, mixed
and inactive masks. Performance depends on hardware and cache residency.
