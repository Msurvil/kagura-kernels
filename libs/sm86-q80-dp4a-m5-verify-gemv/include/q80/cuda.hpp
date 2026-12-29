#pragma once

#include "q80/gemv.hpp"

#include <cuda_runtime_api.h>

namespace q80 {

enum class LoadPolicy { cached, streaming };

// Asynchronous. Pass device buffers with the same layout and sizes as reference().
// No allocation, synchronization, attribute queries or stream changes on launch.
[[nodiscard]] cudaError_t launch(Shape shape, const Block* weights, const Block* inputs,
                                 float* output, LoadPolicy policy, cudaStream_t stream) noexcept;

// For preflight checks outside graph capture.
[[nodiscard]] cudaError_t attributes(int m, LoadPolicy policy,
                                     cudaFuncAttributes* result) noexcept;

} // namespace q80
