#include "waterfall/model.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace waterfall {
namespace {

constexpr std::uint64_t bit(StageId id) noexcept {
    return std::uint64_t{1} << id;
}

StageId first(std::uint64_t mask) noexcept {
    return static_cast<StageId>(std::countr_zero(mask));
}

double finite_result(double value) {
    if (!std::isfinite(value)) {
        throw std::overflow_error("non-finite timing or rate");
    }
    return value;
}

void require_positive(double value) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument("hardware peaks and tokens must be finite and positive");
    }
}

void require_nonnegative(double value) {
    if (!(value >= 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument("time and work must be finite and nonnegative");
    }
}

using Times = std::array<double, 5>;

Times rates(const Hardware& hw) {
    const Times peaks{hw.hbm_gb_s, hw.ddr5_gb_s, hw.pcie_gb_s, hw.nvme_gb_s, hw.tflops};
    for (double peak : peaks) {
        require_positive(peak);
    }
    return peaks;
}

Times resource_times(const Times& peaks, const Work& work) {
    Times times{work.hbm_bytes, work.ddr5_bytes, work.pcie_bytes, work.nvme_bytes, work.flops};
    for (std::size_t i = 0; i < times.size(); ++i) {
        require_nonnegative(times[i]);
        const double units = i == 4 ? 1e9 : 1e6;
        times[i] = finite_result((times[i] / units) / peaks[i]);
    }
    return times;
}

Roof largest(const Times& times) {
    constexpr std::array resources{Resource::HBM, Resource::DDR5, Resource::PCIe,
                                   Resource::NVMe, Resource::Compute};
    Roof roof;
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (times[i] > roof.ms) {
            roof = {times[i], resources[i]};
        }
    }
    return roof;
}

double sol(double floor_ms, double measured_ms) {
    if (floor_ms == 0.0) {
        return 0.0;
    }
    if (measured_ms == 0.0) {
        throw std::invalid_argument("nonzero work requires positive time");
    }
    return finite_result(100.0 * (floor_ms / measured_ms));
}

} // namespace

std::string_view lane_name(Lane lane) {
    constexpr std::array<std::string_view, lane_count> names{
        "GpuCompute", "PcieH2D", "CpuMoE", "StorageRead", "GraphLaunchOverhead", "SyncTail"};
    const auto index = static_cast<std::size_t>(lane);
    if (index >= names.size()) {
        throw std::invalid_argument("unknown lane");
    }
    return names[index];
}

void Round::check_id(StageId id) const {
    if (id >= count_) {
        throw std::out_of_range("unknown stage");
    }
}

StageId Round::add(Stage value, std::initializer_list<StageId> after) {
    if (count_ == max_stages) {
        throw std::length_error("stage capacity exceeded");
    }
    std::uint64_t mask = 0;
    for (StageId id : after) {
        check_id(id);
        if ((mask & bit(id)) != 0) {
            throw std::invalid_argument("duplicate predecessor");
        }
        mask |= bit(id);
    }
    parents_[count_] = mask;
    stages_[count_] = value;
    return count_++;
}

void Round::add_edge(StageId from, StageId to) {
    check_id(from);
    check_id(to);
    if (from == to || (parents_[to] & bit(from)) != 0) {
        throw std::invalid_argument("self edge or duplicate edge");
    }
    parents_[to] |= bit(from);
}

void Round::remove_edge(StageId from, StageId to) {
    check_id(from);
    check_id(to);
    if ((parents_[to] & bit(from)) == 0) {
        throw std::invalid_argument("edge does not exist");
    }
    parents_[to] &= ~bit(from);
}

Stage& Round::stage(StageId id) {
    check_id(id);
    return stages_[id];
}

const Stage& Round::stage(StageId id) const {
    check_id(id);
    return stages_[id];
}

std::uint64_t Round::predecessors(StageId id) const {
    check_id(id);
    return parents_[id];
}

Roof roofline(const Hardware& hardware, const Work& work) {
    return largest(resource_times(rates(hardware), work));
}

Timeline evaluate(const Round& round) {
    Timeline timeline;
    timeline.count = round.size();
    if (timeline.count == 0) {
        throw std::invalid_argument("empty round");
    }
    require_positive(round.tokens_per_round);
    const Times peaks = rates(round.hardware);
    Times totals{};
    std::array<StageId, max_stages> order;
    std::array<StageId, max_stages> path_parent;
    std::array<double, max_stages> roof_finish;
    auto& metrics = timeline.metrics;
    auto& times = timeline.stages;

    // Select the lowest ready ID, independent of the order in which edges were added.
    auto pending = ~std::uint64_t{0} >> (max_stages - timeline.count);
    auto sinks = pending;
    for (std::size_t step = 0; step < timeline.count; ++step) {
        auto candidates = pending;
        while (candidates && (round.predecessors(first(candidates)) & pending)) {
            candidates &= candidates - 1;
        }
        if (!candidates) {
            throw std::invalid_argument("cycle in round graph");
        }
        const StageId id = first(candidates);
        order[step] = id;
        pending &= ~bit(id);
        const Stage& stage = round.stage(id);
        lane_name(stage.lane);
        require_nonnegative(stage.ms);
        auto& timing = times[id];
        const Times demands = resource_times(peaks, stage.work);
        for (std::size_t r = 0; r < totals.size(); ++r) {
            totals[r] = finite_result(totals[r] + demands[r]);
        }
        timing.floor = largest(demands);
        timing.sol_percent = sol(timing.floor.ms, stage.ms);

        double roof_start = 0.0;
        path_parent[id] = max_stages;
        const auto parents = round.predecessors(id);
        sinks &= ~parents;
        for (auto mask = parents; mask; mask &= mask - 1) {
            const StageId p = first(mask);
            if (path_parent[id] == max_stages || times[p].finish_ms > timing.start_ms) {
                timing.start_ms = times[p].finish_ms;
                path_parent[id] = p;
            }
            roof_start = std::max(roof_start, roof_finish[p]);
        }
        timing.finish_ms = finite_result(timing.start_ms + stage.ms);
        roof_finish[id] = finite_result(roof_start + timing.floor.ms);
        metrics.roof_ms = std::max(metrics.roof_ms, roof_finish[id]);
    }

    // Select a true sink so a zero-duration terminal barrier stays on the path.
    StageId last = first(sinks);
    for (auto mask = sinks; mask; mask &= mask - 1) {
        const StageId id = first(mask);
        if (times[id].finish_ms > times[last].finish_ms) {
            last = id;
        }
    }
    metrics.round_ms = times[last].finish_ms;
    if (metrics.round_ms == 0.0) {
        throw std::invalid_argument("a round needs positive elapsed time");
    }
    // Parallel stages can share a bandwidth ceiling even on different paths.
    metrics.roof_ms = std::max(metrics.roof_ms, largest(totals).ms);
    metrics.sol_percent = sol(metrics.roof_ms, metrics.round_ms);
    metrics.tok_s = finite_result(1000.0 * (round.tokens_per_round / metrics.round_ms));

    // Propagate gaps backwards, avoiding subtraction of two independently summed paths.
    for (StageId id = 0; id < timeline.count; ++id) {
        times[id].slack_ms = metrics.round_ms - times[id].finish_ms;
    }
    for (std::size_t k = timeline.count; k > 0; --k) {
        const StageId id = order[k - 1];
        for (auto mask = round.predecessors(id); mask; mask &= mask - 1) {
            auto& parent = times[first(mask)];
            const double gap = times[id].start_ms - parent.finish_ms;
            parent.slack_ms = std::min(parent.slack_ms, gap + times[id].slack_ms);
        }
    }
    std::array<double, lane_count> lane_ms{};
    for (StageId id = last; id != max_stages; id = path_parent[id]) {
        times[id].on_path = true;
        const Stage& stage = round.stage(id);
        lane_ms[static_cast<std::size_t>(stage.lane)] += stage.ms;
    }
    const auto dominant = std::max_element(lane_ms.begin(), lane_ms.end());
    metrics.bottleneck = static_cast<Lane>(dominant - lane_ms.begin());
    return timeline;
}

} // namespace waterfall
