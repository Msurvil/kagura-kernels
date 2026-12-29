#pragma once

#include "prefill_split/solver.hpp"

#include <bitset>

namespace prefill_split::detail {

// Experts still to be decided are provisionally on the GPU.
struct State {
    Ticks cpu_ticks{};
    Ticks gpu_ticks{};
    std::uint64_t cpu_bytes{};
    std::bitset<max_experts> on_cpu{};

    void offload(std::size_t index, const Cost& cost) noexcept {
        cpu_ticks += cost.cpu_ticks;
        gpu_ticks -= cost.gpu_ticks;
        cpu_bytes += cost.expert.weight_bytes;
        on_cpu[index] = true;
    }
};

inline Plan failure(Status status) noexcept {
    Plan plan;
    plan.status = status;
    return plan;
}

} // namespace prefill_split::detail
