#include <dualram/sweep.hpp>
#include "detail.hpp"

#include <algorithm>
#include <cmath>

namespace dualram {

Sweep::Sweep(Model model, LayerConfig prototype, Bandwidth bandwidth)
    : model_(model), prototype_(prototype), bandwidth_(bandwidth) {
    detail::validate_model(model_);
    prototype_.host = {};
    detail::uniform_reservation(model_, prototype_);
    for (double speed : {bandwidth.vram, bandwidth.ram, bandwidth.pcie, bandwidth.nvme}) {
        if (!std::isfinite(speed) || speed <= 0)
            throw std::invalid_argument("bandwidth must be finite and positive");
    }
}

std::vector<HostSplit> Sweep::splits() const {
    const auto budget = model_.host_budget_bytes / model_.topology.num_layers;
    const std::uint64_t eligible = model_.topology.num_experts - prototype_.core_slots;
    const auto last = std::min(eligible, budget / model_.mid_bytes);
    std::vector<HostSplit> result;
    result.reserve(detail::length(last + 1));
    for (std::uint64_t mid = 0; mid <= last; ++mid) {
        const auto left = budget - mid * model_.mid_bytes;
        const auto low = std::min(eligible - mid, left / model_.low_bytes);
        result.push_back({static_cast<std::uint32_t>(mid), static_cast<std::uint32_t>(low)});
    }
    return result;
}

void Sweep::finish(Row& row) const {
    const auto& p = row.rates;
    const double mid = static_cast<double>(model_.mid_bytes);
    const double low = static_cast<double>(model_.low_bytes);
    const double host = p[index(Tier::HostMid)] * mid + p[index(Tier::HostLow)] * low;
    const double cold = p[index(Tier::ColdMiss)] * (row.split.mid ? mid : low);
    const double vram = p[index(Tier::FastCoreMid)] * mid + p[index(Tier::FastDynLow)] * low
                      + host + cold;
    row.mid_coverage = p[index(Tier::FastCoreMid)] + p[index(Tier::HostMid)];
    const double requests = static_cast<double>(model_.topology.requests_per_round());
    row.round_ms = requests / 1e6 * (vram / bandwidth_.vram + host / bandwidth_.ram
                  + (host + cold) / bandwidth_.pcie + cold / bandwidth_.nvme);
    if (!std::isfinite(row.round_ms)) throw std::overflow_error("round latency overflow");
}

std::vector<Row> Sweep::analyze(std::span<const HostSplit> candidates,
                                std::span<const double> weights, std::size_t rounds) const {
    if (weights.size() != model_.topology.num_experts || !rounds)
        throw std::invalid_argument("require one weight per expert and positive rounds");
    const auto count = detail::product(rounds, model_.topology.requests_per_round());
    double peak = 0;
    for (double w : weights) {
        if (!std::isfinite(w) || w < 0)
            throw std::invalid_argument("weights must be finite and nonnegative");
        peak = std::max(w, peak);
    }
    if (peak == 0) throw std::invalid_argument("weights have zero mass");

    // Reverse accumulation preserves small tail probabilities for skewed ranks.
    std::vector<double> tail(detail::length(detail::sum(weights.size(), 1)), 0);
    for (std::size_t i = weights.size(); i > 0; --i)
        tail[i - 1] = tail[i] + weights[i - 1] / peak;

    std::vector<Row> rows;
    rows.reserve(candidates.size());
    auto layout = prototype_;
    for (auto split : candidates) {
        layout.host = split;
        Row row;
        row.split = split;
        row.host_bytes = detail::uniform_reservation(model_, layout).host;
        std::size_t first = 0;
        const auto take = [&](std::size_t slots) {
            const auto last = first + std::min(slots, weights.size() - first);
            const double mass = (tail[first] - tail[last]) / tail[0];
            first = last;
            return mass;
        };
        row.rates[index(Tier::FastCoreMid)] = take(layout.core_slots);
        row.rates[index(Tier::FastDynLow)] = take(layout.dynamic_slots);
        row.rates[index(Tier::HostMid)] = take(split.mid);
        row.rates[index(Tier::HostLow)] = take(split.low);
        row.rates[index(Tier::ColdMiss)] = tail[first] / tail[0];
        const auto bytes = split.mid ? model_.mid_bytes : model_.low_bytes;
        row.cold_bytes = row.rates[index(Tier::ColdMiss)] * static_cast<double>(count)
                       * static_cast<double>(bytes);
        finish(row);
        rows.push_back(row);
    }
    return rows;
}

std::vector<Row> Sweep::simulate(std::span<const HostSplit> candidates,
                                 std::span<const Request> trace,
                                 std::size_t warmup_requests) const {
    if (warmup_requests >= trace.size())
        throw std::invalid_argument("at least one measured request required");
    auto layout = prototype_;
    std::vector<Row> rows;
    rows.reserve(candidates.size());
    for (auto split : candidates) {
        layout.host = split;
        Row row;
        row.split = split;
        row.host_bytes = detail::uniform_reservation(model_, layout).host;
        Router router(model_, layout);
        if (router.route_batch(trace.first(warmup_requests)) != RouteStatus::Ok)
            throw std::invalid_argument("invalid warmup request");
        router.clear_counters();
        if (router.route_batch(trace.subspan(warmup_requests)) != RouteStatus::Ok)
            throw std::invalid_argument("invalid measured request");
        const auto& stats = router.counters();
        row.observed = Observed{stats, router.cold_bytes()};
        const double total = static_cast<double>(stats.total());
        for (std::size_t i = 0; i < tier_count; ++i)
            row.rates[i] = static_cast<double>(stats.counts[i]) / total;
        row.cold_bytes = static_cast<double>(row.observed->cold_bytes);
        finish(row);
        rows.push_back(row);
    }
    return rows;
}

} // namespace dualram
