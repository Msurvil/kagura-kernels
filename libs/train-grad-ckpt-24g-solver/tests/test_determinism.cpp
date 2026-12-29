#include "check.hpp"
#include "grad_ckpt/planner.hpp"

#include <array>

int main() {
    using namespace grad_ckpt;
    std::array<Layer, 80> layers{};
    std::array<Action, layers.size()> expected{}, actual{};
    constexpr Bytes unit = GiB / 16;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        layers[i] = {11000000 + i % 5 * 1000000, 22000000, (6 + i % 7) * unit, unit, 0};
    }
    Workspace workspace(65536);
    for (const std::size_t size : {40U, 80U}) {
        const Problem problem{std::span(layers).first(size), 24 * GiB, 12 * GiB};
        const auto plan = std::span(actual).first(size);
        const auto baseline = solve_full(problem, plan);
        const auto reference = solve_exact(problem, std::span(expected).first(size));
        CHECK(baseline && reference && reference.metrics.step_ns < baseline.metrics.step_ns);
        for (int run = 0; run < 8; ++run) {
            actual.fill(Action::OffloadToHost);
            const auto result = solve_exact(problem, plan, workspace);
            CHECK(result && result.metrics == reference.metrics);
            CHECK(result.metrics.peak_gpu_bytes <= problem.vram_budget);
            CHECK(simulate(problem, plan).metrics == result.metrics);
            for (std::size_t i = 0; i < size; ++i) {
                CHECK(actual[i] == expected[i]);
            }
        }
        Workspace precise(workspace.states_used());
        CHECK(solve_exact(problem, plan, precise).metrics == reference.metrics);
        Workspace short_by_one(workspace.states_used() - 1);
        CHECK(solve_exact(problem, plan, short_by_one).status == Status::workspace_exhausted);
    }

    layers.fill(Layer{});
    const auto tied = solve_exact({layers, 0}, actual, workspace);
    CHECK(tied && tied.metrics.step_ns == 0);
    for (auto action : actual) {
        CHECK(action == Action::KeepInVram);
    }
}
