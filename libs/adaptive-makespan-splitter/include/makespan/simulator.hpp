// SPDX-License-Identifier: MIT
#pragma once

#include "makespan/online.hpp"

#include <span>
#include <vector>

namespace makespan {

struct Events {
    double gpu_us{};
    double cpu_us{};
    double makespan_us{};
    Observations observed{};
};

// Replay one dispatch, processing one release event per NVMe read.
[[nodiscard]] Events simulate_layer(const Layer& actual, Count k_cpu);

[[nodiscard]] double simulate_static_round(std::span<const Layer> layers, double pct);
[[nodiscard]] double simulate_optimal_round(std::span<const Layer> layers);

// Layers execute serially. The index identifies a layer across successive rounds.
class OnlineSimulator {
public:
    // Simulated service measurements are noise-free, so favor recent samples.
    explicit OnlineSimulator(Bandwidth priors = {}, double alpha = 0.75, double deadband = 0.02);
    [[nodiscard]] double simulate_round(std::span<const Layer> actual);
    [[nodiscard]] Bandwidth estimate() const noexcept { return estimator_.estimate(); }

private:
    BandwidthEstimator estimator_;
    SplitHysteresis initial_;
    std::vector<SplitHysteresis> history_;
};

} // namespace makespan
