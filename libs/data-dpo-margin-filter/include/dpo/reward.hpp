#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace dpo {

struct PreferencePair {
    std::uint64_t prompt_id;
    std::uint32_t chosen_len;
    std::uint32_t rejected_len;
    double chosen_score;
    double rejected_score;
    double logp_chosen;
    double logp_rejected;
    double ref_logp_chosen;
    double ref_logp_rejected;

    [[nodiscard]] constexpr std::int64_t length_diff() const noexcept {
        return static_cast<std::int64_t>(chosen_len) - rejected_len;
    }

    [[nodiscard]] constexpr double win() const noexcept {
        return chosen_score == rejected_score ? 0.5 : (chosen_score > rejected_score ? 1.0 : 0.0);
    }

    bool operator==(const PreferencePair&) const = default;
};

struct RewardConfig {
    double beta{0.1};
    double length_penalty{0.0};  // Reward units per extra chosen token.
};

struct Reward {
    double delta_r;
    double adjusted;
};

[[nodiscard]] Reward reward(const PreferencePair& pair, RewardConfig config = {});

struct BiasStats {
    std::size_t count{};
    double mean_length_diff{};
    // Pearson correlations are absent when either variable has zero variance.
    std::optional<double> win_correlation;
    std::optional<double> preference_correlation;
};

[[nodiscard]] BiasStats bias_stats(std::span<const PreferencePair> pairs);

} // namespace dpo
