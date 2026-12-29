#include "check.hpp"
#include "grad_ckpt/planner.hpp"

#include <array>
#include <limits>

int main() {
    using namespace grad_ckpt;
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    Workspace empty(0);
    CHECK(solve_exact({{}, 0}, {}, empty));
    CHECK(solve_exact({{}, 0, 1}, {}, empty).status == Status::infeasible);
    std::array layers{Layer{}};
    std::array actions{Action::KeepInVram};
    Problem problem{layers, 0};
    CHECK(solve_exact(problem, actions, empty).status == Status::workspace_exhausted);
    CHECK(solve_exact(problem, actions).metrics.step_ns == 0);
    CHECK(solve_exact(problem, {}).status == Status::invalid_input);
    actions[0] = static_cast<Action>(255);
    CHECK(simulate(problem, actions).status == Status::invalid_input);
    problem.pcie_gbps = 0;
    CHECK(solve_exact(problem, actions).status == Status::invalid_input);
    problem.pcie_gbps = 1;
    layers[0].m_act = 1;
    CHECK(solve_exact(problem, actions).status == Status::infeasible);

    problem.vram_budget = max;
    layers[0] = Layer{max, 0, max, 1};
    const auto limit = solve_exact(problem, actions);
    CHECK(limit && limit.metrics.step_ns == max && limit.metrics.peak_gpu_bytes == max);
    CHECK(solve_full(problem, actions).status == Status::infeasible);
    problem.fixed_gpu_bytes = 1;
    CHECK(solve_exact(problem, actions).status == Status::infeasible);
    problem.fixed_gpu_bytes = 0;
    layers[0].c_bwd_ns = 1;
    CHECK(solve_exact(problem, actions).status == Status::overflow);
    actions[0] = Action::KeepInVram;
    CHECK(simulate(problem, actions).status == Status::overflow);

    layers[0] = Layer{max / 2 + 1, 0, 1, 0};
    CHECK(solve_full(problem, actions).status == Status::overflow);
    CHECK(solve_exact(problem, actions)); // Only replay overflows.
    layers[0] = Layer{0, 0, max, 0};
    actions[0] = Action::OffloadToHost;
    CHECK(simulate(problem, actions).status == Status::overflow);
    problem.pcie_gbps = 3;
    const auto transfer = simulate(problem, actions);
    CHECK(transfer && transfer.metrics.step_ns == 2 * (max / 3));

    std::array pair{Layer{4, 1, 4, 1, max}, Layer{1, 2, 4, 0}};
    std::array plan{Action::KeepInVram, Action::KeepInVram};
    CHECK(solve_exact({pair, 4}, plan).status == Status::overflow);
    const auto feasible = solve_exact({pair, 5}, plan);
    CHECK(feasible && feasible.metrics.step_ns == 12);
    CHECK(plan[0] == Action::Recompute);
    Workspace tight(2);
    CHECK(solve_exact({pair, 5}, plan, tight).status == Status::workspace_exhausted);
    CHECK(tight.states_used() == 2);
}
