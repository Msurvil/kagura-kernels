#pragma once

#include "trainer.hpp"

#include <cuda_runtime_api.h>

namespace kld_lora::cuda {

// Pointers here refer to device memory. Launches are asynchronous on stream.
// The caller supplies valid teacher rows as described in trainer.hpp.
struct Teacher {
    const int* ids;
    const float* probs;
    const float* tail;
};

void distill(Distillation d, const float* logits, Teacher teacher, double* losses,
             float* d_logits, cudaStream_t stream = nullptr);

void forward(LoRA s, const float* x, const float* w, const float* adapters,
             float* y, float* hidden, cudaStream_t stream = nullptr);

void backward(LoRA s, const float* x, const float* w, const float* adapters,
              const float* hidden, const float* dy, float* grad, float* dx,
              float* d_hidden, bool accumulate = false, cudaStream_t stream = nullptr);

// norm_workspace[norm_workspace_size] holds the pre-clip norm in element 0
// after completion. Pass 1 / total_rows as gradient_scale for a batch mean.
void adamw(const AdamW& opt, int step, std::size_t count, float* params,
           const float* grad, float* m, float* v, double* norm_workspace,
           double gradient_scale = 1.0, cudaStream_t stream = nullptr);

// Throws on CUDA error or any compiled kernel with localSizeBytes != 0.
void verify_no_local_memory();

} // namespace kld_lora::cuda
