#include "check.hpp"
#include "grad_ckpt/sweep.hpp"

#include <array>
#include <limits>

int main() {
    using namespace grad_ckpt;
    constexpr std::array per_token{Layer{2, 7, 10, 2, 11}, Layer{3, 2, 13, 1, 0}};
    std::array<Layer, 2> scaled{};
    for (std::uint32_t seq = 2048; seq <= 32768; seq *= 2) {
        for (std::uint32_t batch = 1; batch <= 8; ++batch) {
            CHECK(scale_per_token(per_token, seq, batch, scaled) == Status::ok);
            CHECK(scaled[0].c_fwd_ns == 2 * seq * batch);
            CHECK(scaled[0].c_bwd_ns == 7 * seq * batch);
            CHECK(scaled[0].m_ckpt == 2 * seq * batch);
            CHECK(scaled[0].t_offload_ns == 11 * seq * batch);
            CHECK(scaled[1].t_offload_ns == 0);
            CHECK(scaled[1].m_act == 13 * seq * batch);
        }
    }
    CHECK(scale_per_token(per_token, 0, 1, scaled) == Status::invalid_input);
    CHECK(scale_per_token(per_token, 1, 0, scaled) == Status::invalid_input);
    CHECK(scale_per_token(per_token, 1, 2, {}) == Status::invalid_input);
    CHECK(scale_per_token(scaled, 2, 1, scaled) == Status::ok);
    scaled[1].m_act = std::numeric_limits<Bytes>::max();
    CHECK(scale_per_token(scaled, 2, 1, scaled) == Status::overflow);

    constexpr std::array layers{per_token[0], per_token[1], Layer{6, 8, 7, 3, 4},
                                Layer{3, 1, 9, 2, 10}};
    std::array<Action, layers.size()> actions{};
    std::array<Metrics, 65> points{};
    Workspace workspace(256);
    const Problem problem{layers, 64, 5, 2};
    const auto curve = pareto_curve(problem, actions, workspace, points);
    CHECK(curve.status == Status::ok && curve.count >= 3);
    for (std::size_t i = 1; i < curve.count; ++i) {
        CHECK(points[i - 1].peak_gpu_bytes > points[i].peak_gpu_bytes);
        CHECK(points[i - 1].step_ns < points[i].step_ns);
    }
    // The cheapest feasible point must match a fresh solve at every byte.
    for (Bytes budget = 0; budget <= problem.vram_budget; ++budget) {
        const auto exact = solve_exact({layers, budget, 5, 2}, actions, workspace);
        std::size_t i = 0;
        while (i < curve.count && points[i].peak_gpu_bytes > budget) {
            ++i;
        }
        if (i == curve.count) {
            CHECK(exact.status == Status::infeasible);
        } else {
            CHECK(exact && points[i].step_ns == exact.metrics.step_ns);
        }
    }
    CHECK(pareto_curve(problem, actions, workspace, std::span(points).first(1)).status
          == Status::output_too_short);
    CHECK(pareto_curve({layers, 0}, actions, workspace, points).status == Status::infeasible);
    // Zero compute hides no copy time. Only the minimum peak belongs on
    // the curve, even when the first solve uses both buffers at once.
    constexpr std::array tied{Layer{30, 0, 7, 1, 4}, Layer{0, 0, 5, 5, 10},
                              Layer{0, 0, 5, 5, 10}};
    const auto triple = std::span(actions).first(3);
    CHECK(solve_exact({tied, 12}, triple, workspace).metrics.peak_gpu_bytes == 12);
    const auto plateau = pareto_curve({tied, 12}, triple, workspace, points);
    CHECK(plateau.status == Status::ok && plateau.count == 2);
    CHECK(points[0].peak_gpu_bytes == 10 && points[0].step_ns == 38);
    CHECK(points[1].peak_gpu_bytes == 7 && points[1].step_ns == 58);
    const auto zero = pareto_curve({{}, 0}, {}, workspace, points);
    CHECK(zero.status == Status::ok && zero.count == 1 && points[0].peak_gpu_bytes == 0);
}
