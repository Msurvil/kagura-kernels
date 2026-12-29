#include "preempt_sched/simulator.hpp"

#include <algorithm>
#include <stdexcept>

namespace preempt_sched {
namespace {

void percentiles(std::vector<Time>& samples, Time& p50, Time& p99) {
    if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        // Nearest rank, with zero-based indices and no floating-point rounding.
        const auto n = samples.size();
        p50 = samples[(n - 1) / 2];
        p99 = samples[n - 1 - n / 100];
    }
}

} // namespace

SimulationResult simulate(std::span<const Request> workload, Policy policy, SchedulerConfig config) {
    DualSloScheduler scheduler(workload.size(), config, policy);
    SimulationResult result;
    if (workload.empty()) {
        return result;
    }

    auto& requests = result.requests;
    auto& metrics = result.metrics;
    requests.reserve(workload.size());
    auto start = Time::max();
    for (const auto& spec : workload) {
        requests.emplace_back(spec);
        start = std::min(start, spec.arrival);
    }

    std::vector<Time> ttfts;
    std::vector<Time> itls;
    ttfts.reserve(workload.size());
    auto now = start;
    while (ttfts.size() != requests.size()) {
        const auto plan = scheduler.plan_next_step(now, requests);
        if (plan.allocations.empty()) {
            // No work is ready. Jump directly to the next arrival.
            auto next = Time::max();
            for (const auto& r : requests) {
                if (r.state() != State::Completed) {
                    next = std::min(next, r.ready_since());
                }
            }
            if (next <= now) {
                throw std::logic_error("scheduler made no progress");
            }
            now = next;
            continue;
        }
        if (plan.duration > Time::max() - now) {
            throw std::overflow_error("simulation clock overflow");
        }
        now += plan.duration;
        ++metrics.steps;
        metrics.total_tokens += plan.prefill_tokens + plan.decode_tokens;
        for (const auto& op : plan.allocations) {
            auto& r = requests[op.request_index];
            if (op.work == Work::Decode && r.decode_remaining() < r.request().decode_tokens) {
                itls.push_back(now - r.ready_since());
            }
            r.advance(op.work, op.tokens, now);
            if (r.state() == State::Completed) {
                ttfts.push_back(r.ttft());
                metrics.requests_meeting_slos += r.met_slos() ? 1u : 0u;
            }
        }
    }

    percentiles(ttfts, metrics.ttft_p50, metrics.ttft_p99);
    percentiles(itls, metrics.itl_p50, metrics.itl_p99);
    metrics.elapsed = now - start;
    metrics.slo_attainment_percent = 100.0 * static_cast<double>(metrics.requests_meeting_slos) /
                                     static_cast<double>(workload.size());
    metrics.tokens_per_second = static_cast<double>(metrics.total_tokens) /
                                std::chrono::duration<double>(metrics.elapsed).count();
    return result;
}

} // namespace preempt_sched
