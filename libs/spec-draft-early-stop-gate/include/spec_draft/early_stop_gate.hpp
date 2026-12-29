#pragma once

#include "spec_draft/uncertainty.hpp"

#include <array>
#include <cstdint>
#include <limits>

namespace spec_draft {

inline constexpr std::size_t max_draft_length = 256;

enum class Policy { confidence, expected_gain, ewma };

struct GateConfig {
    Policy policy = Policy::ewma;
    std::size_t k_min = 1;
    std::size_t k_max = 6;
    double confidence_threshold = 0.65;
    double cost_ratio = 0.4;
    double min_margin = 0.0;
    double max_entropy = std::numeric_limits<double>::infinity();
    double max_entropy_rise = 0.75;
    double target_acceptance = 0.8;
    double ewma_alpha = 0.05;
    double threshold_gain = 0.5;
    double temperature_rate = 0.02;

    [[nodiscard]] bool valid() const noexcept;
};

enum class StopReason { none, length_limit, entropy, entropy_rise, margin, confidence, cost };

struct Step {
    std::size_t length;
    Uncertainty uncertainty;
    double survival;
    double calibrated_confidence;
    StopReason reason;

    [[nodiscard]] bool stop() const noexcept { return reason != StopReason::none; }
};

struct Calibration {
    std::uint64_t samples;
    double raw_ece;
    double scaled_ece;
    double temperature;
};

class EarlyStopGate {
public:
    // Invalid configurations throw std::invalid_argument at construction.
    explicit EarlyStopGate(GateConfig config = {});

    // The decision includes this token. Invalid inputs and attempts to draft
    // past a stop return nullopt without changing the round.
    [[nodiscard]] std::optional<Step> step(std::span<const double> top_m) noexcept;
    [[nodiscard]] std::optional<Step> step(std::span<const float> top_m) noexcept;

    // One verification per stopped round. An invalid prefix leaves it intact.
    [[nodiscard]] bool verify(std::size_t accepted_prefix) noexcept;

    // Abandon the current round without training on it.
    void discard() noexcept;

    [[nodiscard]] std::size_t length() const noexcept { return length_; }
    [[nodiscard]] bool stopped() const noexcept { return stopped_; }
    [[nodiscard]] double acceptance_ewma() const noexcept { return acceptance_; }
    [[nodiscard]] double threshold() const noexcept;
    [[nodiscard]] Calibration calibration() const noexcept;

private:
    struct Prediction {
        double raw;
        double scaled;
    };
    using Histogram = std::array<double, 10>; // Sum of confidence minus label per bin.

    Step advance(Uncertainty uncertainty) noexcept;
    StopReason decide(const Uncertainty& uncertainty, double scaled) const noexcept;
    static void record(Histogram& bins, double confidence, double label) noexcept;
    double ece(const Histogram& bins) const noexcept;

    GateConfig config_;
    std::array<Prediction, max_draft_length> predictions_{};
    std::size_t length_ = 0;
    bool stopped_ = false;
    double survival_ = 1.0;
    double previous_entropy_ = 0.0;

    double acceptance_;
    double inverse_temperature_ = 1.0;
    Histogram raw_{};
    Histogram scaled_{};
    std::uint64_t samples_ = 0;
};

} // namespace spec_draft
