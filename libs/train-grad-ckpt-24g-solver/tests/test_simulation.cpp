#include "check.hpp"
#include "grad_ckpt/planner.hpp"

#include <array>
#include <cmath>

int main() {
    using namespace grad_ckpt;
    constexpr std::array layers{Layer{2, 3, 20, 2}, Layer{5, 8, 10, 4}, Layer{7, 10, 6, 1}};
    constexpr std::array actions{Action::KeepInVram, Action::Recompute, Action::KeepInVram};
    Problem problem{layers, 39, 5};
    const auto result = simulate(problem, actions);
    CHECK(result);
    // The middle layer holds both its checkpoint and its working activation.
    CHECK(result.metrics.peak_gpu_bytes == 5 + 20 + 4 + 10);
    CHECK(result.metrics.compute_ns == 35);
    CHECK(result.metrics.recompute_ns == 5);
    CHECK(result.metrics.exposed_transfer_ns == 0);
    CHECK(result.metrics.step_ns == 40);
    CHECK(std::abs(result.metrics.recomputation_overhead_percent() - 100.0 / 7.0) < 1e-12);
    --problem.vram_budget;
    CHECK(simulate(problem, actions).status == Status::infeasible);

    constexpr std::array keep{Action::KeepInVram, Action::KeepInVram, Action::KeepInVram};
    problem.vram_budget = 41;
    const auto stored = simulate(problem, keep);
    CHECK(stored && stored.metrics.peak_gpu_bytes == 41);
    CHECK(stored.metrics.step_ns == 35);
    CHECK(stored.metrics.recomputation_overhead_percent() == 0.0);

    const auto empty = simulate({{}, 17, 17}, {});
    CHECK(empty && empty.metrics.peak_gpu_bytes == 17);
    CHECK(empty.metrics.step_ns == 0);
    CHECK(empty.metrics.recomputation_overhead_percent() == 0.0);
}
