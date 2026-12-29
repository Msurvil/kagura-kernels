#include "grad_ckpt/planner.hpp"
#include "model.hpp"

#include <algorithm>
#include <cassert>

namespace grad_ckpt {
namespace {

struct Schedule {
    Bytes live;
    Bytes budget;
    Metrics metrics{};

    bool allocate(Bytes bytes) noexcept {
        if (bytes > budget - live) {
            return false;
        }
        live += bytes;
        metrics.peak_gpu_bytes = std::max(metrics.peak_gpu_bytes, live);
        return true;
    }

    void release(Bytes bytes) noexcept {
        assert(bytes <= live);
        live -= bytes;
    }

    bool charge(Nanoseconds& counter, Nanoseconds duration) noexcept {
        if (!detail::add_time(metrics.step_ns, duration)) {
            return false;
        }
        counter += duration;
        return true;
    }
};

} // namespace

Result simulate(const Problem& problem, std::span<const Action> actions) noexcept {
    const auto status = detail::validate(problem, actions.size());
    if (status != Status::ok) {
        return {status};
    }
    Schedule run{problem.fixed_gpu_bytes, problem.vram_budget};
    auto& metrics = run.metrics;
    metrics.peak_gpu_bytes = run.live;
    const auto layers = problem.layers;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto action = actions[i];
        if (action != Action::KeepInVram && action != Action::OffloadToHost &&
            action != Action::Recompute) {
            return {Status::invalid_input};
        }
        const Bytes boundary = action == Action::Recompute ? layer.m_ckpt : 0;
        // An outbound copy holds the previous activation until it joins.
        // If both allocations cannot coexist, finish the copy first.
        Bytes release_after_forward = 0;
        if (i != 0 && actions[i - 1] == Action::OffloadToHost) {
            const auto& previous = layers[i - 1];
            const Bytes free = run.budget - run.live;
            const bool overlap = boundary <= free && layer.m_act <= free - boundary;
            const auto duration = detail::transfer(problem, previous);
            if (!run.charge(metrics.exposed_transfer_ns,
                            detail::exposed(duration, overlap ? layer.c_fwd_ns : 0))) {
                return {Status::overflow};
            }
            if (overlap) {
                release_after_forward = previous.m_act;
            } else {
                run.release(previous.m_act);
            }
        }
        if (!run.allocate(boundary) || !run.allocate(layer.m_act)) {
            return {Status::infeasible};
        }
        if (!run.charge(metrics.compute_ns, layer.c_fwd_ns)) {
            return {Status::overflow};
        }
        run.release(release_after_forward);
        if (action == Action::Recompute) {
            run.release(layer.m_act);
        }
    }

    // No neighboring compute can hide the final outbound transfer.
    if (!layers.empty() && actions.back() == Action::OffloadToHost) {
        if (!run.charge(metrics.exposed_transfer_ns, detail::transfer(problem, layers.back()))) {
            return {Status::overflow};
        }
        run.release(layers.back().m_act);
    }

    bool prefetched = false;
    for (std::size_t end = layers.size(); end != 0; --end) {
        const auto i = end - 1;
        const auto& layer = layers[i];
        const bool replay = actions[i] == Action::Recompute;
        if (replay || (actions[i] == Action::OffloadToHost && !prefetched)) {
            if (!run.allocate(layer.m_act)) {
                return {Status::infeasible};
            }
            if (!replay && !run.charge(metrics.exposed_transfer_ns, detail::transfer(problem, layer))) {
                return {Status::overflow};
            }
        }

        // A successful prefetch occupies VRAM throughout replay and backward.
        // Otherwise the next iteration loads the activation after this one frees.
        prefetched = false;
        if (i != 0 && actions[i - 1] == Action::OffloadToHost) {
            const auto& previous = layers[i - 1];
            prefetched = run.allocate(previous.m_act);
            if (prefetched) {
                auto stall = detail::exposed(detail::transfer(problem, previous), layer.c_bwd_ns);
                if (replay) {
                    stall = detail::exposed(stall, layer.c_fwd_ns);
                }
                if (!run.charge(metrics.exposed_transfer_ns, stall)) {
                    return {Status::overflow};
                }
            }
        }
        if ((replay && !run.charge(metrics.recompute_ns, layer.c_fwd_ns)) ||
            !run.charge(metrics.compute_ns, layer.c_bwd_ns)) {
            return {Status::overflow};
        }
        run.release(layer.m_act);
        if (replay) {
            run.release(layer.m_ckpt);
        }
    }
    assert(run.live == problem.fixed_gpu_bytes);
    return {Status::ok, metrics};
}

Result solve_full(const Problem& problem, std::span<Action> actions) noexcept {
    return solve_uniform(problem, 1, actions);
}

Result solve_uniform(const Problem& problem, std::size_t k, std::span<Action> actions) noexcept {
    if (k == 0 || actions.size() != problem.layers.size()) {
        return {Status::invalid_input};
    }
    for (std::size_t i = 0; i < actions.size(); ++i) {
        actions[i] = i % k == 0 ? Action::Recompute : Action::KeepInVram;
    }
    return simulate(problem, actions);
}

} // namespace grad_ckpt
