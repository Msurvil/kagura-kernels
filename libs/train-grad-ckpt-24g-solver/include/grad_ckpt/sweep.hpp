#pragma once

#include "grad_ckpt/planner.hpp"

namespace grad_ckpt {

// Linear workload model. Source and destination may be identical or disjoint.
[[nodiscard]] Status scale_per_token(std::span<const Layer> per_token,
                                     std::uint32_t sequence_length,
                                     std::uint32_t batch_size,
                                     std::span<Layer> output) noexcept;

struct CurveResult {
    Status status;
    std::size_t count{};
};

// Emit every nondominated (peak_gpu_bytes, step_ns) pair up to vram_budget,
// in descending order of peak. The actions buffer is scratch space.
[[nodiscard]] CurveResult pareto_curve(Problem, std::span<Action> scratch,
                                       Workspace&, std::span<Metrics> points) noexcept;

} // namespace grad_ckpt
