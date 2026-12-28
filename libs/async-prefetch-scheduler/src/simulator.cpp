// SPDX-License-Identifier: MIT
#include "aps/simulator.hpp"
#include "detail.hpp"

#include <algorithm>
#include <optional>

namespace aps {
namespace {

using detail::product;
using detail::sum;

Cycle transfer_cycles(const SimulationConfig& cfg) {
    if (!cfg.clock_hz || !cfg.bandwidth_bytes_per_second || !cfg.bytes_per_expert) {
        throw std::invalid_argument("clock, bandwidth and transfer size must be positive");
    }
    const auto work = product(cfg.bytes_per_expert, cfg.clock_hz);
    const auto rate = cfg.bandwidth_bytes_per_second;
    return work / rate + (work % rate != 0);
}

struct Transfer {
    Cycle start;
    Cycle finish;
};

// One FIFO payload link. Request latencies overlap, payloads serialize.
// No speculative batch can survive past the start of its target's compute.
class Link {
public:
    Link(const SimulationConfig& cfg, PrefetchScheduler& scheduler, SimulationResult& result)
        : cfg_(cfg), scheduler_(scheduler), result_(result),
          service_(transfer_cycles(cfg)), events_(scheduler.capacity()) {}

    void issue(std::span<const Ticket> batch, Cycle now, Cycle boundary) {
        if (batch.empty()) return;
        eligible_ = sum(now, cfg_.queue_latency_cycles);
        Cycle cursor = eligible_;
        for (const auto& ticket : batch) {
            const auto finish = sum(cursor, service_);
            events_[ticket.slot] = {cursor, finish};
            if (finish <= boundary) complete(ticket);
            cursor = finish;
        }
        result_.prefetch_issued += batch.size();
    }

    Cycle resolve(const Resolution& work, Cycle now) {
        for (const auto& ticket : work.cancelled) {
            const auto event = events_[ticket.slot];
            std::uint64_t wasted = 0;
            if (event.finish <= now) {
                wasted = cfg_.bytes_per_expert;
            } else if (event.start < now) {
                // Strictly less than a full transfer, so the product fits.
                wasted = (now - event.start) * cfg_.bandwidth_bytes_per_second / cfg_.clock_hz;
            }
            result_.wasted_io_bytes = sum(result_.wasted_io_bytes, wasted);
        }
        result_.cancellations += work.cancelled.size();

        // Pins retain FIFO order. Preserve the active transfer's progress and
        // collapse holes left by cancelled transfers that had not yet started.
        Cycle cursor = now;
        for (const auto& ticket : work.pinned) {
            const auto event = events_[ticket.slot];
            if (scheduler_.ready(ticket)) {
                ++result_.prefetch_hits;
            } else {
                ++result_.late_prefetches;
                cursor = event.start < now ? event.finish : sum(std::max(cursor, eligible_), service_);
                complete(ticket);
            }
        }
        const auto demanded = static_cast<std::uint64_t>(work.demand.size());
        const auto useful = static_cast<std::uint64_t>(work.pinned.size());
        result_.useful_prefetch_bytes = sum(result_.useful_prefetch_bytes, product(useful, cfg_.bytes_per_expert));
        result_.demand_bytes = sum(result_.demand_bytes, product(demanded, cfg_.bytes_per_expert));
        if (demanded) {
            const auto eligible = sum(now, cfg_.queue_latency_cycles);
            cursor = sum(std::max(cursor, eligible), product(demanded, service_));
        }

        // The reference schedule sees the same resident set and one demand batch per layer.
        const auto requests = useful + demanded;
        result_.nonresident_requests += requests;
        if (requests) {
            const auto duration = sum(cfg_.queue_latency_cycles, product(requests, service_));
            result_.demand_only_cycles = sum(result_.demand_only_cycles, duration);
        }
        result_.stall_cycles = sum(result_.stall_cycles, cursor - now);
        return cursor;
    }

private:
    void complete(const Ticket& ticket) {
        if (!scheduler_.complete(ticket)) throw std::logic_error("invalid completion event");
    }

    const SimulationConfig& cfg_;
    PrefetchScheduler& scheduler_;
    SimulationResult& result_;
    Cycle service_;
    std::vector<Transfer> events_;
    Cycle eligible_{};
};

double ratio(std::uint64_t a, std::uint64_t b) {
    return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0;
}

} // namespace

SimulationResult simulate(const Trace& trace, const SimulationConfig& config,
                          Predictor* predictor, const ResidentSet* resident) {
    const auto tokens = trace.tokens();
    const auto shape = trace.shape;
    const auto& times = config.layer_compute_cycles;
    if (!times.empty() && times.size() != shape.num_layers) {
        throw std::invalid_argument("expected one compute duration per layer");
    }
    if (predictor && predictor->shape() != shape) throw std::invalid_argument("predictor shape mismatch");
    std::optional<ResidentSet> empty;
    if (!resident) resident = &empty.emplace(shape);

    const auto budget = predictor ? config.prefetch_budget_slots : 0;
    PrefetchScheduler scheduler(shape, budget);
    SimulationResult result;
    Link link(config, scheduler, result);
    std::vector<Expert> candidates(shape.num_experts);
    if (predictor) predictor->reset();

    for (std::size_t token = 0; token < tokens; ++token) {
        for (Layer l = 0; l < shape.num_layers; ++l) {
            const auto actual = trace.at(token, l);
            const Resolution work = scheduler.begin_layer(l, actual, *resident);
            result.resident_hits += actual.size() - work.demand.size() - work.pinned.size();
            const Cycle start = link.resolve(work, result.total_cycles);
            const Cycle compute = times.empty() ? config.compute_cycles : times[l];
            result.total_cycles = sum(start, compute);
            result.demand_only_cycles = sum(result.demand_only_cycles, compute);

            if (predictor && budget) {
                predictor->observe(l, actual);
                if (l + 1 < shape.num_layers) {
                    const Route future = predictor->needs_lookahead() ? trace.at(token, l + 1) : Route{};
                    // Rank enough candidates to backfill after filtering resident experts.
                    const auto extra = std::min<std::size_t>(shape.num_experts - budget, resident->count(l + 1));
                    auto output = std::span(candidates).first(budget + extra);
                    const auto n = predictor->predict(l, actual, output, future);
                    if (n > output.size()) throw std::logic_error("predictor exceeded output size");
                    link.issue(scheduler.plan(output.first(n), *resident), start, result.total_cycles);
                }
            }
            scheduler.end_layer();
        }
    }

    result.prefetch_hit_rate = ratio(result.prefetch_hits, result.nonresident_requests);
    result.useful_bytes_ratio = ratio(result.useful_prefetch_bytes,
                                       sum(result.useful_prefetch_bytes, result.wasted_io_bytes));
    result.total_stall_ms = 1000.0 * ratio(result.stall_cycles, config.clock_hz);
    result.effective_tok_s = ratio(tokens, result.total_cycles) * static_cast<double>(config.clock_hz);
    result.speedup = result.total_cycles ? ratio(result.demand_only_cycles, result.total_cycles) : 1.0;
    return result;
}

} // namespace aps
