// SPDX-License-Identifier: MIT
#pragma once

#include "makespan/splitter.hpp"

#include <optional>

namespace makespan {

// Exclusive service times, excluding queue stalls, launches and overlap.
struct Sample {
    std::uint64_t bytes{};
    double busy_us{};
};

struct Observations {
    Sample cpu{};
    Sample pcie{};
    Sample nvme{};
};

class BandwidthEstimator {
public:
    explicit BandwidthEstimator(Bandwidth priors = {}, double alpha = 0.2);
    void observe(const Observations& samples) noexcept;
    [[nodiscard]] Bandwidth estimate() const noexcept { return current_; }

private:
    Bandwidth current_;
    double alpha_;
};

// Keep one instance per layer. The deadband bounds predicted relative slowdown.
class SplitHysteresis {
public:
    explicit SplitHysteresis(double deadband = 0.02);
    [[nodiscard]] Split choose(const Layer& layer);

private:
    double deadband_;
    std::optional<double> previous_pct_;
};

} // namespace makespan
