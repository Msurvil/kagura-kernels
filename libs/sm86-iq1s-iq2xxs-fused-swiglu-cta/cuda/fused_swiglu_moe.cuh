// SPDX-License-Identifier: MIT
#pragma once

#include "fused_swiglu/moe.hpp"
#include <cuda_runtime.h>

namespace fused_swiglu::gpu {

// Addresses in the plan and activation pointers are device addresses.
// The launches enqueue work on stream and never allocate or synchronize.
// x, inter, y must be disjoint and sized as in the host API.
cudaError_t launch_fused(const Plan& plan, const float* x, float* y,
                         cudaStream_t stream = nullptr) noexcept;

enum class BaselineGrid { parallel, single_cta };

cudaError_t launch_unfused(const Plan& plan, const float* x, float* inter, float* y,
                           cudaStream_t stream = nullptr,
                           BaselineGrid grid = BaselineGrid::parallel) noexcept;

struct KernelResources {
    cudaFuncAttributes fused;
    cudaFuncAttributes w13;
    cudaFuncAttributes w2;
};
cudaError_t resources(KernelResources& result) noexcept;

class FusedSwigluGraphRunner {
public:
    FusedSwigluGraphRunner() = default;
    ~FusedSwigluGraphRunner();
    FusedSwigluGraphRunner(const FusedSwigluGraphRunner&) = delete;
    FusedSwigluGraphRunner& operator=(const FusedSwigluGraphRunner&) = delete;

    // Use an explicit idle stream. Capture fixes plan and pointer values.
    // Fill their buffers in stream order before replay. Recapture to reroute.
    cudaError_t capture(const Plan& plan, const float* x, float* y,
                        cudaStream_t stream) noexcept;
    cudaError_t replay(cudaStream_t stream = nullptr) const noexcept;

private:
    cudaGraphExec_t executable_ = nullptr;
};

} // namespace fused_swiglu::gpu
