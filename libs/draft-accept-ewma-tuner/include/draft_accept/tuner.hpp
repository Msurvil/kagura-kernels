#pragma once

#include "draft_accept/tracker.hpp"

namespace draft_accept {

struct TunerConfig {
    TrackerConfig tracker{};
    std::size_t initial_width = 1;
    std::size_t dwell_rounds = 5;
    double delta_pct = 1.0;
};

class AdaptiveWidthTuner {
public:
    explicit AdaptiveWidthTuner(const TunerConfig& config = {});

    // Report the actual executed width, which may differ from the recommendation.
    // Only valid observations advance the dwell counter.
    [[nodiscard]] bool observe(RoundTiming timing,
                               std::span<const double> conditional_rates) noexcept;
    [[nodiscard]] bool observe_prefix(RoundTiming timing, std::size_t accepted) noexcept;

    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] const EwmaTracker& tracker() const noexcept { return tracker_; }

    // A zero streak means no pending switch and candidate() == width().
    [[nodiscard]] std::size_t candidate() const noexcept { return candidate_; }
    [[nodiscard]] std::size_t streak() const noexcept { return streak_; }

private:
    void decide() noexcept;

    EwmaTracker tracker_;
    std::size_t width_;
    std::size_t dwell_rounds_;
    double gain_factor_;
    std::size_t candidate_;
    std::size_t streak_ = 0;
};

}  // namespace draft_accept
