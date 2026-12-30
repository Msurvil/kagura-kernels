#pragma once

#include <dpo/reward.hpp>

#include <compare>
#include <vector>

namespace dpo {

enum class MarginDecision { Keep, LowMargin, SuspectedFlip };

struct MarginThresholds {
    double tau_min{0.1};
    double tau_flip{1.0};
};

struct MarginCounts {
    std::size_t kept{};
    std::size_t low_margin{};
    std::size_t suspected_flips{};
};

// All selection functions preserve input order and accept the input as output.
// The output span must have room for the full input.
class MarginFilter {
public:
    explicit MarginFilter(MarginThresholds thresholds = {}, RewardConfig rewards = {});
    [[nodiscard]] MarginDecision classify(const PreferencePair& pair) const;
    [[nodiscard]] MarginCounts apply(std::span<const PreferencePair> input,
                                     std::span<PreferencePair> output) const;

private:
    MarginThresholds thresholds_;
    RewardConfig rewards_;
};

struct LengthConfig {
    std::uint64_t seed{};
    std::uint32_t max_gap_mismatch{};  // Zero requires exact cancellation.
};

class LengthDebiasFilter {
public:
    explicit LengthDebiasFilter(std::size_t capacity, LengthConfig config = {});
    [[nodiscard]] std::size_t apply(std::span<const PreferencePair> input,
                                    std::span<PreferencePair> output);

private:
    struct Candidate {
        std::uint64_t stratum;
        bool longer;
        std::uint32_t gap;
        std::uint64_t priority;
        std::size_t index;

        auto operator<=>(const Candidate&) const = default;
    };

    LengthConfig config_;
    std::vector<Candidate> candidates_;
    std::vector<unsigned char> keep_;
};

} // namespace dpo
