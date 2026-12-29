#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include "wddm/timing.hpp"

#include <cuda_runtime_api.h>
#include <memory>

namespace wddm {

// False for missing drivers, absent devices or a current device below sm_86.
[[nodiscard]] bool cuda_device_available();

// Call on the current device before using the low-level enqueue API.
// Checks both kernels and throws if either reports any local memory.
void check_cuda_kernels();

// Asynchronous, capture-safe launch on caller-owned storage and stream.
void enqueue_layer(float* device_data, std::size_t elements, float bias, cudaStream_t stream);

// Owns one nonblocking stream, all storage and any pre-instantiated graphs.
// Construct, use and destroy on the same current device. Not thread-safe.
class CudaRunner {
public:
    CudaRunner(Plan plan, std::size_t elements);
    ~CudaRunner();
    CudaRunner(const CudaRunner&) = delete;
    CudaRunner& operator=(const CudaRunner&) = delete;

    // Restores the input before starting the clock. GPU times are populated
    // only on instrumented runs. Use plain samples for tuning.
    [[nodiscard]] Measurement sample(bool instrument = false);
    [[nodiscard]] bool matches_reference();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace wddm
