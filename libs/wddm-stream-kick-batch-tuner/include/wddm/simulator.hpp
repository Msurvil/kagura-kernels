#pragma once

#include "wddm/timing.hpp"

#include <span>

namespace wddm {

// All costs are integer nanoseconds. Defaults are illustrative inputs.
struct Model {
    Nanoseconds launch_ns = 1'200;
    Nanoseconds query_ns = 4'000;
    Nanoseconds graph_launch_ns = 3'000;
    Nanoseconds graph_node_ns = 100;
    Nanoseconds dispatch_ns = 3'000;
    Nanoseconds transit_ns = 2'000;
    std::size_t buffer_capacity = 64;     // Query path only. Zero disables.
    Nanoseconds timeout_ns = 50'000;      // From first buffered launch. Zero disables.
    Nanoseconds record_ns = 600;
    Nanoseconds visibility_ns = 500;
    Nanoseconds poll_ns = 200;            // Positive cost per cudaEventQuery.
    Nanoseconds poll_pause_ns = 0;        // Between unsuccessful polls.
};

struct KernelEvent {
    Nanoseconds release_ns;               // Batch left the host buffer.
    Nanoseconds ready_ns;                 // Batch became visible to the GPU.
    Nanoseconds start_ns;
    Nanoseconds finish_ns;
    constexpr bool operator==(const KernelEvent&) const = default;
};

struct Simulation {
    Measurement time{};
    Nanoseconds first_start_ns = 0;
    Nanoseconds last_finish_ns = 0;
    std::size_t batches = 0;              // Requested queries or graph launches.
    std::size_t dispatches = 0;           // Actual nonempty command buffers.
    constexpr bool operator==(const Simulation&) const = default;
};

// Single FIFO stream, one duration per kernel. Optional caller-owned timeline.
// Invalid plans, zero-cost polls and short trace storage throw invalid_argument.
// All overflowing timeline arithmetic throws overflow_error.
[[nodiscard]] Simulation simulate(Plan plan, const Model& model,
                                  std::span<const Nanoseconds> durations,
                                  std::span<KernelEvent> trace = {});

} // namespace wddm
