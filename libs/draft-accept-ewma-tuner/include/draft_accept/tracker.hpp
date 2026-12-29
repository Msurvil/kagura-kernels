#pragma once

#include <array>
#include <cstddef>
#include <span>

namespace draft_accept {

inline constexpr std::size_t max_width = 16;
inline constexpr std::size_t max_positions = max_width - 1;
using AcceptanceProfile = std::array<double, max_positions>;
using VerifyTimes = std::array<double, max_width>;

struct TrackerConfig {
    double tau_fast = 1.5;
    double tau_slow = 12.0;
    double initial_alpha = 0.5;
    double draft_ms_per_token = 0.2;
    VerifyTimes verify_ms = [] {
        VerifyTimes costs{};
        costs.fill(1.0);
        return costs;
    }();
};

struct RoundTiming {
    std::size_t width;
    double draft_ms;  // Total for all width - 1 proposals, including rejected ones.
    double verify_ms;
};

struct DualEwma {
    double fast;
    double slow;
};

struct Prediction {
    double expected_accepted;
    double round_ms;
    double tokens_per_ms;
};

using Predictions = std::array<Prediction, max_width>;

// Array indexes are zero based. Position k and width M use k - 1 and M - 1.
class EwmaTracker {
public:
    explicit EwmaTracker(const TrackerConfig& config = {});

    // Conditional rates for consecutive positions starting at the first draft.
    // Independent batch telemetry can cover more positions than this round.
    // Invalid input leaves all estimates unchanged.
    [[nodiscard]] bool observe(RoundTiming timing,
                               std::span<const double> conditional_rates) noexcept;

    // Record successes up to the first rejection, leaving the suffix unobserved.
    [[nodiscard]] bool observe_prefix(RoundTiming timing, std::size_t accepted) noexcept;

    [[nodiscard]] Predictions predict() const noexcept;
    [[nodiscard]] const auto& alpha() const noexcept { return alpha_; }
    [[nodiscard]] const auto& verify_ms() const noexcept { return verify_ms_; }
    [[nodiscard]] DualEwma draft_ms_per_token() const noexcept { return draft_; }

private:
    void update(DualEwma& state, double sample) const noexcept;

    DualEwma gain_{};
    DualEwma draft_{};
    std::array<DualEwma, max_positions> alpha_{};
    std::array<DualEwma, max_width> verify_ms_{};
};

}  // namespace draft_accept
