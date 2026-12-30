#include <dpo/reward.hpp>

#include "detail.hpp"

#include <algorithm>

namespace dpo {

Reward reward(const PreferencePair& pair, RewardConfig config) {
    detail::validate(config);
    detail::validate(pair);
    const double chosen = pair.logp_chosen - pair.ref_logp_chosen;
    const double rejected = pair.logp_rejected - pair.ref_logp_rejected;
    const double delta = config.beta * (chosen - rejected);
    const double adjusted = delta - config.length_penalty * static_cast<double>(pair.length_diff());
    if (!std::isfinite(delta) || !std::isfinite(adjusted)) {
        throw std::overflow_error("Reward outside finite range");
    }
    return {delta, adjusted};
}

BiasStats bias_stats(std::span<const PreferencePair> pairs) {
    BiasStats stats;
    double mean_win = 0.0;
    double win_ss = 0.0;
    double length_ss = 0.0;
    double cross = 0.0;
    double square_sum = 0.0;
    for (const auto& pair : pairs) {
        detail::validate(pair);
        const double win = pair.win();
        const double length = static_cast<double>(pair.length_diff());
        const double n = static_cast<double>(++stats.count);
        const double dw = win - mean_win;
        const double dl = length - stats.mean_length_diff;
        mean_win += dw / n;
        stats.mean_length_diff += dl / n;
        win_ss += dw * (win - mean_win);
        length_ss += dl * (length - stats.mean_length_diff);
        cross += dw * (length - stats.mean_length_diff);
        square_sum += length * length;
    }
    if (win_ss > 0.0 && length_ss > 0.0) {
        stats.win_correlation = std::clamp(cross / std::sqrt(win_ss * length_ss), -1.0, 1.0);
    }
    // Mirroring the chosen label gives observations (1, d) and (0, -d).
    // Their Pearson coefficient simplifies to mean(d) / rms(d).
    if (square_sum > 0.0) {
        const double rms = std::sqrt(square_sum / static_cast<double>(stats.count));
        stats.preference_correlation = std::clamp(stats.mean_length_diff / rms, -1.0, 1.0);
    }
    return stats;
}

} // namespace dpo
