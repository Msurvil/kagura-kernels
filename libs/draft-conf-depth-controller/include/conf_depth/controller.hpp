#pragma once

#include "conf_depth/calibration.hpp"
#include "conf_depth/features.hpp"

#include <array>
#include <optional>
#include <span>

namespace conf_depth {

inline constexpr int depth_limit = 8;

struct Config {
    int k_min = 1;
    int k_max = depth_limit;
    double tau_stop = 0.10;
    double draft_ms = 0.10;
    // Entry t - 1 is the total cost of verifying a block of t proposals.
    std::array<double, depth_limit> verify_ms{1.00, 1.04, 1.08, 1.12, 1.16, 1.20, 1.24, 1.28};
    double decay = 0.995;
};

enum class StopReason { none, max_depth, low_survival, marginal_loss };

struct Decision {
    int depth;
    Features features;
    double alpha;
    double survival;
    double expected_committed;
    double utility;  // Expected committed tokens per millisecond.
    std::optional<double> next_utility;
    StopReason reason;

    [[nodiscard]] bool stop() const noexcept { return reason != StopReason::none; }
};

class Controller {
public:
    explicit Controller(Config config = {});

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Calibrator& calibration() const noexcept { return calibration_; }

    // Begin a new block, keeping all calibration history.
    void reset() noexcept;

    // Call once per generated proposal. Without a separate forecast for the
    // next top probability, this step's conditional acceptance is carried forward.
    // Invalid input or a finished block returns nullopt without advancing.
    [[nodiscard]] std::optional<Decision> step(
        std::span<const float> top, std::optional<double> next_confidence = {}) noexcept;
    [[nodiscard]] std::optional<Decision> step(
        std::span<const double> top, std::optional<double> next_confidence = {}) noexcept;

    bool observe(double confidence, bool accepted) noexcept {
        return calibration_.observe(confidence, accepted);
    }

private:
    std::optional<Decision> advance(std::optional<Features> features,
                                    std::optional<double> next_confidence) noexcept;

    Config config_;
    Calibrator calibration_;
    std::array<double, depth_limit> costs_{};
    int depth_ = 0;
    double survival_ = 1.0;
    double expected_ = 1.0;
    bool finished_ = false;
};

}  // namespace conf_depth
