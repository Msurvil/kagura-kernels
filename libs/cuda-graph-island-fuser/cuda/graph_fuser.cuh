#pragma once

#include "graph_fuser/replay.hpp"

#include <memory>

namespace graph_fuser {

// Select the first device compatible with the sm_86 / compute_86 build.
bool select_cuda_device();

// Single-owner, single-stream replay. Keep the current device fixed
// from construction through destruction.
class CudaReplay {
public:
    CudaReplay(const Dag& dag, const Plan& plan);
    ~CudaReplay();
    CudaReplay(const CudaReplay&) = delete;
    CudaReplay& operator=(const CudaReplay&) = delete;

    Frame replay(const Frame& input, const Parameters& params);
    // submit + finish is equivalent to replay. Only one round may be in flight.
    // submit waits for any required CPU routes but leaves the result pending.
    void submit(const Frame& input, const Parameters& params);
    Frame finish();
    // Optional. Rebind the captured upload to one of two pinned input slots.
    void select_input_slot(std::size_t slot);
    const ReplayStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace graph_fuser
