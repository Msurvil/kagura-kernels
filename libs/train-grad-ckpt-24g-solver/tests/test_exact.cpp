#include "check.hpp"
#include "grad_ckpt/planner.hpp"

#include <array>
#include <cstdint>
#include <limits>

namespace {
using namespace grad_ckpt;

std::uint32_t sample(std::uint32_t bound) {
    static std::uint32_t seed = 719;
    seed = seed * 1664525U + 1013904223U;
    return (seed >> 8) % bound;
}

void compare(const Problem& problem, std::span<Action> plan, Workspace& workspace) {
    std::size_t choices = 1;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        choices *= 3;
    }
    constexpr auto sentinel = std::numeric_limits<Nanoseconds>::max();
    auto best = sentinel;
    for (std::size_t code = 0; code < choices; ++code) {
        auto digits = code;
        for (auto& action : plan) {
            action = static_cast<Action>(digits % 3);
            digits /= 3;
        }
        const auto candidate = simulate(problem, plan);
        if (candidate && candidate.metrics.step_ns < best) {
            best = candidate.metrics.step_ns;
        }
    }
    const auto exact = solve_exact(problem, plan, workspace);
    if (best == sentinel) {
        CHECK(exact.status == Status::infeasible);
    } else {
        CHECK(exact && exact.metrics.step_ns == best);
        CHECK(exact.metrics.peak_gpu_bytes <= problem.vram_budget);
        CHECK(simulate(problem, plan).metrics == exact.metrics);
    }
}
} // namespace

int main() {
    using namespace grad_ckpt;
    constexpr std::array mixed{Layer{5, 10, 12, 2, 100}, Layer{20, 10, 11, 3, 1},
                               Layer{20, 10, 11, 1, 100}, Layer{20, 10, 11, 1, 100}};
    std::array<Action, mixed.size()> chosen{};
    const auto optimal = solve_exact({mixed, 24}, chosen);
    constexpr std::array expected{Action::Recompute, Action::OffloadToHost,
                                  Action::KeepInVram, Action::KeepInVram};
    CHECK(optimal && optimal.metrics.step_ns == 110 && chosen == expected);
    CHECK(optimal.metrics.peak_gpu_bytes == 24);

    Workspace workspace(4096);
    for (Bytes budget = 0; budget <= 48; ++budget) {
        compare({mixed, budget}, chosen, workspace);
    }

    std::array<Layer, 7> layers{};
    std::array<Action, layers.size()> actions{};
    for (std::size_t trial = 0; trial < 280; ++trial) {
        const auto n = trial % layers.size() + 1;
        for (auto& layer : layers) {
            layer = {sample(21), sample(31), sample(26), sample(14),
                     sample(2) == 0 ? 0 : sample(32)};
        }
        Problem problem{std::span(layers).first(n), sample(100), sample(10), 1 + sample(6)};
        compare(problem, std::span(actions).first(n), workspace);
    }
}
