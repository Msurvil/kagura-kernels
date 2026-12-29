#include "state.hpp"

#include <algorithm>
#include <limits>
#include <new>
#include <utility>

namespace prefill_split {

Workspace::Workspace(std::size_t states_per_frontier) : capacity_(states_per_frontier) {
    if (capacity_ > std::numeric_limits<std::size_t>::max() / sizeof(detail::State) / 2) {
        throw std::bad_array_new_length{};
    }
    if (capacity_ != 0) {
        states_ = std::make_unique<detail::State[]>(2 * capacity_);
    }
}

Workspace::~Workspace() = default;

Plan Layer::optimal(Workspace& workspace) const noexcept {
    workspace.peak_ = 0;
    if (status_ != Status::ok) {
        return detail::failure(status_);
    }
    if (count_ == 0) {
        return finish({});
    }
    if (workspace.capacity_ == 0) {
        return detail::failure(Status::workspace_exhausted);
    }

    const auto upper = timing(greedy_state()).makespan_ticks;
    auto* current = workspace.states_.get();
    auto* next = current + workspace.capacity_;
    current[0] = {};
    current[0].gpu_ticks = all_gpu_ticks_;
    std::size_t size = 1;
    workspace.peak_ = size;
    Ticks undecided_gpu = all_gpu_ticks_;

    for (std::size_t i = count_; i-- > 0;) {
        const auto& item = costs_[i];
        undecided_gpu -= item.gpu_ticks;
        // The GPU transition preserves the sorted keys. The CPU transition
        // translates every key by the same pair, so a linear merge suffices.
        std::size_t gpu = 0;
        std::size_t cpu = 0;
        std::size_t written = 0;
        while (gpu < size || cpu < size) {
            bool take_cpu = gpu == size;
            bool take_gpu = cpu == size;
            if (gpu < size && cpu < size) {
                const auto cpu_key = std::pair{current[cpu].cpu_ticks + item.cpu_ticks,
                                               current[cpu].cpu_bytes + item.expert.weight_bytes};
                const auto gpu_key = std::pair{current[gpu].cpu_ticks, current[gpu].cpu_bytes};
                take_cpu = cpu_key <= gpu_key;
                take_gpu = gpu_key <= cpu_key;
            }

            // For equal keys all future stalls coincide. Keep the lower GPU
            // total. Processing descending IDs gives this CPU choice priority
            // at the lowest differing ID in case of a complete tie.
            detail::State candidate;
            if (take_cpu && (!take_gpu ||
                current[cpu].gpu_ticks - item.gpu_ticks <= current[gpu].gpu_ticks)) {
                candidate = current[cpu];
                candidate.offload(i, item);
            } else {
                candidate = current[gpu];
            }
            cpu += static_cast<std::size_t>(take_cpu);
            gpu += static_cast<std::size_t>(take_gpu);

            // Only committed work is a lower bound. Stalls can shrink.
            if (candidate.cpu_ticks > upper || candidate.gpu_ticks - undecided_gpu > upper) {
                continue;
            }
            if (written == workspace.capacity_) {
                workspace.peak_ = written;
                return detail::failure(Status::workspace_exhausted);
            }
            next[written++] = candidate;
        }
        std::swap(current, next);
        size = written;
        workspace.peak_ = std::max(workspace.peak_, size);
    }

    // A greedy solution or a dominating state always survives pruning.
    std::size_t best = 0;
    auto best_score = timing(current[0]).makespan_ticks;
    for (std::size_t i = 1; i < size; ++i) {
        const auto score = timing(current[i]).makespan_ticks;
        if (score < best_score) {
            best_score = score;
            best = i;
        }
    }
    return finish(current[best]);
}

} // namespace prefill_split
