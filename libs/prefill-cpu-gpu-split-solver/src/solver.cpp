#include "state.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace prefill_split {

Timing Layer::timing(const detail::State& state) const noexcept {
    const auto quantum = hardware_.quantum_ns;
    Ticks stall = 0;
    if (state.cpu_ticks != 0 && state.gpu_ticks != 0) {
        const double cpu_ns = static_cast<double>(state.cpu_ticks) * quantum;
        const double ddr = hardware_.ddr_gbps;
        const double copy_rate = std::min(ddr, hardware_.pcie_gbps);
        // Keep the comparison in bytes. Dividing to get an average rate first
        // can push an integral stall just above its tick boundary.
        const double excess_bytes = static_cast<double>(state.cpu_bytes)
                                  - cpu_ns * (ddr - copy_rate);
        if (excess_bytes > 0.0) {
            // Both streams advance at the same fraction of their nominal rates
            // until either CPU work or the batched H2D phase runs out.
            const double copy_bytes = static_cast<double>(total_bytes_ - state.cpu_bytes);
            const double concurrent_limit = cpu_ns * copy_rate;
            const double bytes_per_tick = ddr * quantum;
            const double penalty = copy_bytes < concurrent_limit
                ? (excess_bytes * copy_bytes) / (concurrent_limit * bytes_per_tick)
                : excess_bytes / bytes_per_tick;
            stall = static_cast<Ticks>(std::max(1.0, std::ceil(penalty)));
        }
    }
    return {state.cpu_ticks + stall, state.gpu_ticks + stall, stall,
            std::max(state.cpu_ticks, state.gpu_ticks) + stall, quantum};
}

Plan Layer::finish(const detail::State& state) const noexcept {
    Plan plan;
    plan.timing = timing(state);
    plan.cpu_count = state.on_cpu.count();
    plan.gpu_count = count_ - plan.cpu_count;
    std::size_t next_cpu = 0;
    std::size_t next_gpu = plan.cpu_count;
    for (std::size_t i = 0; i < count_; ++i) {
        plan.ids[state.on_cpu[i] ? next_cpu++ : next_gpu++] = costs_[i].expert.id;
    }
    return plan;
}

Plan Layer::evaluate(std::span<const ExpertId> cpu_ids) const noexcept {
    if (status_ != Status::ok) {
        return detail::failure(status_);
    }
    if (cpu_ids.size() > count_) {
        return detail::failure(Status::invalid_partition);
    }
    detail::State state;
    state.gpu_ticks = all_gpu_ticks_;
    const auto table = costs();
    for (const auto id : cpu_ids) {
        const auto item = std::lower_bound(table.begin(), table.end(), id,
            [](const Cost& cost, ExpertId key) { return cost.expert.id < key; });
        if (item == table.end() || item->expert.id != id) {
            return detail::failure(Status::invalid_partition);
        }
        const auto index = static_cast<std::size_t>(item - table.begin());
        if (state.on_cpu[index]) {
            return detail::failure(Status::invalid_partition);
        }
        state.offload(index, *item);
    }
    return finish(state);
}

Plan Layer::threshold(std::uint32_t theta) const noexcept {
    if (status_ != Status::ok) {
        return detail::failure(status_);
    }
    detail::State state;
    state.gpu_ticks = all_gpu_ticks_;
    for (std::size_t i = 0; i < count_; ++i) {
        if (costs_[i].expert.tokens <= theta) {
            state.offload(i, costs_[i]);
        }
    }
    return finish(state);
}

detail::State Layer::greedy_state() const noexcept {
    std::array<std::size_t, max_experts> order{};
    std::iota(order.data(), order.data() + count_, std::size_t{0});
    std::sort(order.data(), order.data() + count_, [this](std::size_t a, std::size_t b) {
        const auto left = Ticks{costs_[a].gpu_ticks} * costs_[b].cpu_ticks;
        const auto right = Ticks{costs_[b].gpu_ticks} * costs_[a].cpu_ticks;
        return left != right ? left > right : a < b;
    });

    detail::State current;
    current.gpu_ticks = all_gpu_ticks_;
    auto best = current;
    Ticks bound = all_gpu_ticks_;
    // Contention can change after a local increase. Score every prefix.
    for (std::size_t i = 0; i < count_; ++i) {
        const auto index = order[i];
        current.offload(index, costs_[index]);
        const auto score = timing(current).makespan_ticks;
        if (score < bound) {
            best = current;
            bound = score;
        }
    }
    return best;
}

Plan Layer::greedy() const noexcept {
    if (status_ != Status::ok) {
        return detail::failure(status_);
    }
    return finish(greedy_state());
}

} // namespace prefill_split
