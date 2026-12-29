// SPDX-License-Identifier: MIT
#pragma once

#include "markov_prefetch.hpp"

#include <iosfwd>

namespace markov_prefetch {

struct TraceShape {
    std::uint32_t batches;
    Layer layers;
    std::uint32_t experts;
    std::uint32_t tokens; // 1..8
    std::uint32_t top_k;
    bool operator==(const TraceShape&) const = default;
};

// Dense in batch, layer, token, route order (route varies fastest).
class Trace {
public:
    Trace(TraceShape shape, std::vector<Expert> ids);
    const TraceShape& shape() const noexcept { return shape_; }
    Experts routes(std::uint32_t batch, Layer layer) const;
    bool operator==(const Trace&) const = default;

private:
    TraceShape shape_;
    std::vector<Expert> ids_;
};

enum class TraceFormat { csv, binary };
Trace read_trace(std::istream& input, TraceFormat format);
void write_trace(std::ostream& output, TraceFormat format, const Trace& trace);

struct SyntheticConfig {
    std::uint32_t seed = 42;
    unsigned one_step_percent = 65;
    unsigned two_step_percent = 15;
};

Trace generate_trace(TraceShape shape, SyntheticConfig config = {});

// A fresh scheduler per replay. The predictor learns online and retains its state.
Metrics replay(const Trace& trace, Predictor& predictor, ScheduleConfig config);

struct Evaluation {
    ScheduleConfig config;
    Metrics metrics;
    bool pareto;
};

// Start cold. Compare policies on the same online predictions and demand.
// Efficient points maximize hit rate and minimize wasted bytes.
std::vector<Evaluation> pareto_sweep(const Trace& trace, ModelConfig model, ScheduleConfig base,
                                     std::span<const double> thresholds,
                                     std::span<const std::uint32_t> budgets);

} // namespace markov_prefetch
