#include "grad_ckpt/planner.hpp"
#include "model.hpp"

#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>

namespace grad_ckpt {
namespace {

struct Row {
    std::size_t first{};
    std::size_t end{};
};

struct CopyCost {
    Nanoseconds send;
    Nanoseconds fetch;

    bool charge(Nanoseconds& elapsed) const noexcept {
        return detail::add_time(elapsed, send) && detail::add_time(elapsed, fetch);
    }
};

constexpr std::array actions{Action::KeepInVram, Action::OffloadToHost, Action::Recompute};
using Frontier = std::array<Row, actions.size()>;
constexpr auto none = std::numeric_limits<std::size_t>::max();

} // namespace

Workspace::Workspace(std::size_t max_states) : states_(max_states) {}

Result solve_exact(const Problem& problem, std::span<Action> output, Workspace& workspace) noexcept {
    auto& states = workspace.states_;
    auto& used = workspace.used_;
    used = 0;
    const auto status = detail::validate(problem, output.size());
    if (status != Status::ok) {
        return {status};
    }
    const auto layers = problem.layers;
    if (layers.empty()) {
        return simulate(problem, output);
    }
    if (states.empty()) {
        return {Status::workspace_exhausted};
    }

    states[used++] = {problem.fixed_gpu_bytes, 0, none, Action::KeepInVram};
    Frontier previous{};
    previous[0] = {0, 1};
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto copy_ns = i == 0 ? 0 : detail::transfer(problem, layers[i - 1]);
        const auto copy_bytes = i == 0 ? 0 : layers[i - 1].m_act;
        const CopyCost serial{copy_ns, copy_ns};
        Frontier next{};
        const auto start = used;
        for (std::size_t index = 0; index < actions.size(); ++index) {
            const auto action = actions[index];
            const bool replay = action == Action::Recompute;
            // Offloading the last layer never frees space for another layer.
            if (action == Action::OffloadToHost && i + 1 == layers.size()) {
                continue;
            }
            const Bytes boundary = replay ? layer.m_ckpt : 0;
            const Bytes retained = action == Action::KeepInVram ? layer.m_act : boundary;
            const Bytes free = problem.vram_budget - layer.m_act;
            if (boundary > free) {
                continue;
            }
            const Bytes resident_limit = free - boundary;
            auto compute = layer.c_fwd_ns;
            if (!detail::add_time(compute, layer.c_bwd_ns) ||
                (replay && !detail::add_time(compute, layer.c_fwd_ns))) {
                continue;
            }
            // The reverse window includes any replay before backward.
            const CopyCost overlapped{detail::exposed(copy_ns, layer.c_fwd_ns),
                                      detail::exposed(copy_ns, compute - layer.c_fwd_ns)};

            // Every predecessor row is sorted by resident bytes. For this
            // action the shift in bytes is constant, so merge the three rows
            // directly, resolving ties before applying the dominance test.
            auto cursors = previous;
            auto& row = next[index];
            row.first = used;
            for (;;) {
                Bytes resident = 0;
                bool found = false;
                for (const auto& cursor : cursors) {
                    if (cursor.first != cursor.end) {
                        const auto bytes = states[cursor.first].resident;
                        if (!found || bytes < resident) {
                            resident = bytes;
                            found = true;
                        }
                    }
                }
                if (!found || resident > resident_limit) {
                    break;
                }

                std::size_t parent = none;
                Nanoseconds best = 0;
                for (auto& cursor : cursors) {
                    if (cursor.first == cursor.end || states[cursor.first].resident != resident) {
                        continue;
                    }
                    const auto candidate = cursor.first++;
                    const auto& state = states[candidate];
                    auto elapsed = state.elapsed;
                    if (state.action == Action::OffloadToHost) {
                        // Resolve both directions of the pending transfer. The
                        // two passes have the same live set during overlap.
                        const bool fits = copy_bytes <= resident_limit - resident;
                        if (!(fits ? overlapped : serial).charge(elapsed)) {
                            continue;
                        }
                    }
                    if (parent == none || elapsed < best) {
                        best = elapsed;
                        parent = candidate;
                    }
                }
                if (parent == none || !detail::add_time(best, compute)) {
                    continue;
                }
                // A smaller resident set can only improve future overlap.
                // Keep precisely the strict improvements in elapsed time.
                if (used > row.first && states[used - 1].elapsed <= best) {
                    continue;
                }
                if (used == states.size()) {
                    return {Status::workspace_exhausted};
                }
                states[used++] = {resident + retained, best, parent, action};
            }
            row.end = used;
        }
        if (start == used) {
            return {Status::overflow};
        }
        previous = next;
    }

    std::size_t winner = none;
    for (const auto& row : previous) {
        if (row.first != row.end && (winner == none ||
            states[row.end - 1].elapsed < states[winner].elapsed)) {
            winner = row.end - 1;
        }
    }
    assert(winner != none);
    auto cursor = winner;
    for (std::size_t end = layers.size(); end != 0; --end) {
        output[end - 1] = states[cursor].action;
        cursor = states[cursor].parent;
    }
    const auto result = simulate(problem, output);
    assert(result && result.metrics.step_ns == states[winner].elapsed);
    return result;
}

Result solve_exact(const Problem& problem, std::span<Action> output) {
    for (std::size_t capacity = 1024; ; capacity *= 2) {
        Workspace workspace(capacity);
        const auto result = solve_exact(problem, output, workspace);
        if (result.status != Status::workspace_exhausted) {
            return result;
        }
        if (capacity > std::numeric_limits<std::size_t>::max() / 2) {
            throw std::length_error("checkpoint planner workspace too large");
        }
    }
}

} // namespace grad_ckpt
