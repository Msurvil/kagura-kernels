#pragma once

#include "grad_ckpt/planner.hpp"

#include <limits>

namespace grad_ckpt::detail {

inline Nanoseconds transfer(const Problem& problem, const Layer& layer) noexcept {
    if (layer.t_offload_ns != 0) {
        return layer.t_offload_ns;
    }
    const auto rate = problem.pcie_gbps;
    return layer.m_act / rate + (layer.m_act % rate != 0);
}

inline Nanoseconds exposed(Nanoseconds transfer_ns, Nanoseconds compute_ns) noexcept {
    return transfer_ns > compute_ns ? transfer_ns - compute_ns : 0;
}

inline bool add_time(Nanoseconds& total, Nanoseconds delta) noexcept {
    if (delta > std::numeric_limits<Nanoseconds>::max() - total) {
        return false;
    }
    total += delta;
    return true;
}

// Each activation must fit by itself. With serial offloads this is also
// sufficient for the existence of a memory-feasible plan.
inline Status validate(const Problem& problem, std::size_t count) noexcept {
    if (problem.layers.size() != count || problem.pcie_gbps == 0) {
        return Status::invalid_input;
    }
    if (problem.fixed_gpu_bytes > problem.vram_budget) {
        return Status::infeasible;
    }
    for (const auto& layer : problem.layers) {
        if (layer.m_act > problem.vram_budget - problem.fixed_gpu_bytes) {
            return Status::infeasible;
        }
    }
    return Status::ok;
}

} // namespace grad_ckpt::detail
