# online-kld-lora-micro-trainer

MIT-licensed C++20 kernels for Top-64 teacher distillation and rank 8–64 LoRA
training on one GPU. The FP64 CPU engine uses the standard library. The optional
`sm_86` backend uses CUDA directly. No framework, BLAS, or package downloads.

## Build and check

Use CMake 3.22+ and a C++20 compiler (GCC, Clang or MSVC 19.44). For CUDA, put
a C++20-capable NVCC on PATH or set `CMAKE_CUDA_COMPILER` when configuring.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_kld_lora_cpu
./build/bench_kld_lora_cuda
```

Multi-config generators place executables under `build/Release`. CUDA defaults
to ON and falls back to CPU when no CUDA compiler is found. GPU tests and the
GPU benchmark return 77 without a compatible driver or device. The benchmark
times forward, loss, backward and AdamW with CUDA events after warmup, excluding
allocations and loss readback. It prints ms/step and loss traces for all three
objectives at ranks 16, 32 and 64.

Run the CPU sanitizers with GCC or Clang.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DKLD_LORA_ENABLE_CUDA=OFF -DKLD_LORA_SANITIZE=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

## One training step

Link `kld_lora` for [CPU spans](include/kld_lora/trainer.hpp) or
`kld_lora_cuda` for [asynchronous device pointers](include/kld_lora/cuda.hpp).
All arrays are contiguous, row-major and non-overlapping. The following uses
caller-owned CPU buffers. See [CpuRun](support/synthetic.hpp) and
[GpuRun](support/device.hpp) for complete examples with allocation.

```cpp
using namespace kld_lora;
LoRA s{rows, inputs, vocab, rank, scale};
forward(s, x, w, params, logits, hidden);
distill({rows, vocab, Loss::ForwardKL, temperature}, logits, teacher, losses, dy);
backward(s, x, w, params, hidden, dy, grad, dx);
auto info = adamw(opt, step, params, grad, m, v, 1.0 / rows);
```

- Freeze `W[outputs,inputs]`. Pack `A[rank,inputs]` followed by `B[outputs,rank]`
  into `params`. Use the same layout for gradients and zero-initialized moments.
  Keep `H = X Aᵀ` until backward. Forward computes `Y = X Wᵀ + scale H Bᵀ`.
- For microbatches, pass `accumulate=false` on the first backward and `true`
  thereafter. Only dA and dB accumulate. Apply AdamW once with
  `gradient_scale = 1 / total_rows` for the mean. The global L2 clip covers
  the whole packed array before moment updates. Zero disables clipping.
  Steps start at 1. Linear warmup reaches the peak, then cosine decay reaches
  the minimum at the last step. The host computes LR and bias corrections once.
- CUDA uses FP32 tensors with FP64 softmax, losses and norm reductions. Supply
  `d_hidden[rows,rank]` and `norm_workspace_size` doubles of scratch. Keep buffers
  alive through stream completion. Two reductions feed one fused AdamW update.
  The loss kernel uses one block per row and a shared table of teacher IDs.

## Distillation contract

Supply finite logits, positive finite temperature T and teacher probabilities
at the desired temperature. Each row has 64 distinct in-range IDs, their
nonnegative probabilities and one tail mass. Masses must sum to one within
`1e-5`. CPU validates rows. CUDA expects valid device data. Omitted tokens share
the tail uniformly. With exactly 64 tokens the tail must be zero. Reverse KL
would diverge on a zero teacher entry, so it replaces only zeros with `1e-30`.
All objectives normalize the resulting teacher row.

Let `p = softmax(logits / T)`, `q` be the teacher, and `u = (p + q) / 2`.
Losses are per row in nats. Gradients differentiate their sum without T² scaling.

| Objective | Row loss | Gradient times T |
| --- | --- | --- |
| Forward KL | KL(q ‖ p) | p − q |
| Reverse KL | KL(p ‖ q) | p ⊙ (log(p/q) − KL(p ‖ q)) |
| JSD | (KL(p ‖ u) + KL(q ‖ u)) / 2 | p ⊙ (log(p/u) − KL(p ‖ u)) / 2 |

Max subtraction precedes temperature scaling. Log probabilities stay in log
space even if probabilities underflow. Unrepresentable logit gaps and outputs
saturate at finite limits. CTest checks dense references, FP64 central
differences (maximum relative error below `1e-3`), accumulation and monotone
synthetic Forward KL and JSD training below `1e-3`. CUDA parity tests use
exact FP32 fixtures and tolerances for general floating-point reductions.

## Memory checks

NVCC treats spill and local-memory warnings as errors. When `cuobjdump` is
available CTest checks the compiled image offline. Call
`kld_lora::cuda::verify_no_local_memory()` after selecting the GPU to check
every kernel's `cudaFuncGetAttributes().localSizeBytes` at runtime.

`estimate_memory({4'200'000'000ULL, 240, 4096, 32, 2048, 32768, 16})` models
4.2B frozen FP32 parameters including the head, 240 square adapted layers,
width 4096, rank 32, 2048 tokens, vocabulary 32768 and checkpoints every 16
layers. It estimates **19.12 GiB** including a 1 GiB reserve, versus **25.71 GiB**
with interval 0. `fits()` requires strictly less than 24 GiB. The estimate counts
adapter training state, saved inputs, one recomputed segment, teacher, logits,
gradients and scratch. The caller manages checkpoint replay and should budget
separately for other model buffers and allocator overhead.
