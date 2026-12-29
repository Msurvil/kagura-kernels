#pragma once

#include "preempt_sched/scheduler.hpp"

namespace preempt_sched {

struct Metrics {
    Time ttft_p50{};
    Time ttft_p99{};
    Time itl_p50{};
    Time itl_p99{};
    std::size_t requests_meeting_slos{};
    double slo_attainment_percent{};
    double tokens_per_second{};
    Time elapsed{};
    std::uint64_t total_tokens{};
    std::uint64_t steps{};

    bool operator==(const Metrics&) const = default;
};

struct SimulationResult {
    Metrics metrics;
    std::vector<RequestState> requests; // Original input order.

    bool operator==(const SimulationResult&) const = default;
};

[[nodiscard]] SimulationResult simulate(std::span<const Request> workload,
                                        Policy policy = Policy::AdaptiveDualSlo,
                                        SchedulerConfig config = {});

} // namespace preempt_sched
