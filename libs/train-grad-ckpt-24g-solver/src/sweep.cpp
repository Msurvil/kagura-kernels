#include "grad_ckpt/sweep.hpp"

#include <limits>

namespace grad_ckpt {

Status scale_per_token(std::span<const Layer> per_token, std::uint32_t sequence_length,
                       std::uint32_t batch_size, std::span<Layer> output) noexcept {
    if (sequence_length == 0 || batch_size == 0 || per_token.size() != output.size()) {
        return Status::invalid_input;
    }
    const auto tokens = static_cast<std::uint64_t>(sequence_length) * batch_size;
    const auto limit = std::numeric_limits<std::uint64_t>::max() / tokens;
    for (const auto& layer : per_token) {
        if (layer.c_fwd_ns > limit || layer.c_bwd_ns > limit || layer.m_act > limit ||
            layer.m_ckpt > limit || layer.t_offload_ns > limit) {
            return Status::overflow;
        }
    }
    for (std::size_t i = 0; i < per_token.size(); ++i) {
        const auto& layer = per_token[i];
        output[i] = {layer.c_fwd_ns * tokens, layer.c_bwd_ns * tokens,
                     layer.m_act * tokens, layer.m_ckpt * tokens, layer.t_offload_ns * tokens};
    }
    return Status::ok;
}

CurveResult pareto_curve(Problem problem, std::span<Action> scratch, Workspace& workspace,
                         std::span<Metrics> points) noexcept {
    std::size_t count = 0;
    for (;;) {
        const auto result = solve_exact(problem, scratch, workspace);
        if (result.status == Status::infeasible && count != 0) {
            break;
        }
        if (!result) {
            return {result.status};
        }
        const auto& metrics = result.metrics;
        if (count == 0 || metrics.step_ns != points[count - 1].step_ns) {
            if (count == points.size()) {
                return {Status::output_too_short};
            }
            ++count;
        }
        points[count - 1] = metrics;

        // This plan remains optimal down to its own peak. A tie at a
        // lower budget replaces the previous point with a cheaper peak.
        if (metrics.peak_gpu_bytes == problem.fixed_gpu_bytes) {
            break;
        }
        problem.vram_budget = metrics.peak_gpu_bytes - 1;
    }
    return {Status::ok, count};
}

} // namespace grad_ckpt
