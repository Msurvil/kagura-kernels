#include "check.hpp"
#include "grad_ckpt/planner.hpp"

#include <array>

int main() {
    using namespace grad_ckpt;
    constexpr Layer layer{10, 20, 10, 2};
    constexpr std::array layers{layer, layer, layer, layer, layer};
    std::array<Action, layers.size()> actions{};
    Problem problem{layers, 50};
    const auto full = solve_full(problem, actions);
    CHECK(full && full.metrics.step_ns == 200);
    CHECK(full.metrics.peak_gpu_bytes == 20);
    for (const auto action : actions) {
        CHECK(action == Action::Recompute);
    }
    CHECK(solve_uniform(problem, 1, actions).metrics == full.metrics);

    const auto every_two = solve_uniform(problem, 2, actions);
    CHECK(every_two && every_two.metrics.step_ns == 180);
    CHECK(every_two.metrics.peak_gpu_bytes == 36);
    CHECK(actions[0] == Action::Recompute && actions[1] == Action::KeepInVram);
    CHECK(actions[2] == Action::Recompute && actions[3] == Action::KeepInVram);
    CHECK(actions[4] == Action::Recompute);

    const auto wide = solve_uniform(problem, 100, actions);
    CHECK(wide && wide.metrics.step_ns == 160 && wide.metrics.peak_gpu_bytes == 42);
    CHECK(solve_uniform(problem, 0, actions).status == Status::invalid_input);
    CHECK(solve_full(problem, std::span(actions).first(4)).status == Status::invalid_input);

    problem.vram_budget = 20;
    CHECK(solve_full(problem, actions));
    CHECK(solve_uniform(problem, 2, actions).status == Status::infeasible);
    const auto optimal = solve_exact(problem, actions);
    CHECK(optimal && optimal.metrics.step_ns == 150);
    CHECK(optimal.metrics.peak_gpu_bytes <= problem.vram_budget);

    problem.vram_budget = 19;
    CHECK(solve_full(problem, actions).status == Status::infeasible);
    CHECK(solve_exact(problem, actions));
    CHECK(solve_full({{}, 0}, {}));
}
