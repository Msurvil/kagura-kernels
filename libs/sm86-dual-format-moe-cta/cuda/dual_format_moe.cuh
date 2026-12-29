// SPDX-License-Identifier: MIT
#pragma once
#include "sm86/moe.hpp"
#include <cuda_runtime.h>

namespace sm86 {

// Non-overlapping device allocations with the same extents as HostBuffers.
// The input is 16-byte aligned, pools 2-byte aligned, slots/output 4-byte aligned.
struct DeviceBuffers {
    const void* core;
    const void* dynamic;
    const float* input;
    std::uint32_t* slots;
    float* output;
};

// Enqueues exactly one kernel. Safe inside an existing stream capture.
cudaError_t launch_dual_moe(const Problem&, DeviceBuffers, cudaStream_t stream = nullptr) noexcept;

// Capture once on an idle non-default stream. The runner owns only the
// executable. Keep device allocations alive and order all accesses on a stream.
class DualFormatGraphRunner {
public:
    DualFormatGraphRunner() noexcept = default;
    ~DualFormatGraphRunner();
    DualFormatGraphRunner(const DualFormatGraphRunner&) = delete;
    DualFormatGraphRunner& operator=(const DualFormatGraphRunner&) = delete;

    cudaError_t capture(const Problem&, DeviceBuffers, cudaStream_t stream) noexcept;
    // Reject invalid host slots before copying. Source must be pinned and
    // remain unchanged until the copy completes.
    cudaError_t update_slots_async(std::span<const std::uint32_t> source,
                                   cudaStream_t stream) const noexcept;
    cudaError_t replay(cudaStream_t stream) const noexcept;
    cudaGraphExec_t executable() const noexcept { return exec_; }
private:
    cudaGraphExec_t exec_ = nullptr;
    std::uint32_t* slots_ = nullptr;
    std::size_t count_ = 0;
    std::uint64_t slot_limit_ = 0;
};
} // namespace sm86
