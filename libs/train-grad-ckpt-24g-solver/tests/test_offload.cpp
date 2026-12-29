#include "check.hpp"
#include "grad_ckpt/planner.hpp"

#include <array>

int main() {
    using namespace grad_ckpt;
    std::array layers{Layer{5, 9, 20, 3, 13}, Layer{7, 11, 15, 3, 5}, Layer{3, 7, 30, 4, 4}};
    std::array actions{Action::OffloadToHost, Action::KeepInVram};
    Problem problem{std::span(layers).first(2), 37, 2};
    const auto overlap = simulate(problem, actions);
    CHECK(overlap && overlap.metrics.peak_gpu_bytes == 37);
    CHECK(overlap.metrics.exposed_transfer_ns == (13 - 7) + (13 - 11));
    CHECK(overlap.metrics.step_ns == 40);

    --problem.vram_budget;
    const auto serial = simulate(problem, actions);
    CHECK(serial && serial.metrics.peak_gpu_bytes == 22);
    CHECK(serial.metrics.exposed_transfer_ns == 26);
    CHECK(serial.metrics.step_ns == 58);

    actions[1] = Action::Recompute;
    problem.vram_budget = 40;
    const auto replay = simulate(problem, actions);
    CHECK(replay && replay.metrics.peak_gpu_bytes == 40);
    CHECK(replay.metrics.recompute_ns == 7);
    CHECK(replay.metrics.exposed_transfer_ns == 6);
    CHECK(replay.metrics.step_ns == 45);

    constexpr std::array all{Action::OffloadToHost, Action::OffloadToHost, Action::OffloadToHost};
    const auto consecutive = simulate({layers, 47, 2}, all);
    CHECK(consecutive && consecutive.metrics.peak_gpu_bytes == 47);
    CHECK(consecutive.metrics.exposed_transfer_ns == 8 + 2 + 8);
    CHECK(consecutive.metrics.step_ns == 60);

    layers[0].t_offload_ns = 0;
    problem.pcie_gbps = 3;
    problem.layers = std::span(layers).first(1);
    const auto rounded = simulate(problem, std::span(actions).first(1));
    CHECK(rounded && rounded.metrics.exposed_transfer_ns == 14);
    CHECK(rounded.metrics.peak_gpu_bytes == 22);

    problem.pcie_gbps = 4;
    CHECK(simulate(problem, std::span(actions).first(1)).metrics.exposed_transfer_ns == 10);
}
