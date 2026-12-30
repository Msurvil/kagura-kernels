#include <dpo/filter.hpp>

#include "detail.hpp"

#include <algorithm>

namespace dpo {

MarginFilter::MarginFilter(MarginThresholds thresholds, RewardConfig rewards)
    : thresholds_(thresholds), rewards_(rewards) {
    detail::validate(rewards);
    if (!std::isfinite(thresholds.tau_min) || thresholds.tau_min < 0.0 ||
        !std::isfinite(thresholds.tau_flip) || thresholds.tau_flip < 0.0) {
        throw std::invalid_argument("Expected finite nonnegative margin thresholds");
    }
}

MarginDecision MarginFilter::classify(const PreferencePair& pair) const {
    const double margin = reward(pair, rewards_).adjusted;
    if (margin < -thresholds_.tau_flip) {
        return MarginDecision::SuspectedFlip;
    }
    return margin < thresholds_.tau_min ? MarginDecision::LowMargin : MarginDecision::Keep;
}

MarginCounts MarginFilter::apply(std::span<const PreferencePair> input,
                                 std::span<PreferencePair> output) const {
    detail::check_output(input, output);
    MarginCounts counts;
    for (const auto& pair : input) {
        switch (classify(pair)) {
        case MarginDecision::Keep:
            output[counts.kept++] = pair;
            break;
        case MarginDecision::LowMargin:
            ++counts.low_margin;
            break;
        case MarginDecision::SuspectedFlip:
            ++counts.suspected_flips;
            break;
        }
    }
    return counts;
}

LengthDebiasFilter::LengthDebiasFilter(std::size_t capacity, LengthConfig config)
    : config_(config), candidates_(capacity), keep_(capacity) {}

std::size_t LengthDebiasFilter::apply(std::span<const PreferencePair> input,
                                      std::span<PreferencePair> output) {
    detail::check_output(input, output);
    if (input.size() > candidates_.size()) {
        throw std::length_error("Length filter capacity exceeded");
    }

    std::size_t count = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& pair = input[i];
        detail::validate(pair);
        const auto diff = pair.length_diff();
        keep_[i] = diff == 0;
        if (diff == 0) {
            continue;
        }
        const auto gap = static_cast<std::uint32_t>(diff > 0 ? diff : -diff);
        const auto shorter = std::min(pair.chosen_len, pair.rejected_len);
        // Quarter-width buckets of longer / shorter, reserving bucket zero for infinity.
        const auto bucket = shorter == 0 ? 0ULL : 1ULL + (4ULL * gap) / shorter;
        const auto outcome = static_cast<std::uint64_t>(2.0 * pair.win());
        candidates_[count++] = {3 * bucket + outcome, diff > 0, gap, detail::key(config_.seed, i), i};
    }

    auto rows = std::span(candidates_).first(count);
    std::sort(rows.begin(), rows.end());
    // Each stratum contains two sorted lists of gaps. If the leading gaps
    // cannot match, the lesser one cannot match anything later either.
    for (std::size_t start = 0; start < count;) {
        const auto stratum = rows[start].stratum;
        auto middle = start;
        while (middle < count && rows[middle].stratum == stratum && !rows[middle].longer) {
            ++middle;
        }
        auto end = middle;
        while (end < count && rows[end].stratum == stratum) {
            ++end;
        }
        auto left = start;
        auto right = middle;
        while (left < middle && right < end) {
            const auto a = rows[left].gap;
            const auto b = rows[right].gap;
            if (a < b && b - a > config_.max_gap_mismatch) {
                ++left;
            } else if (a > b && a - b > config_.max_gap_mismatch) {
                ++right;
            } else {
                keep_[rows[left++].index] = 1;
                keep_[rows[right++].index] = 1;
            }
        }
        start = end;
    }

    std::size_t kept = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (keep_[i]) {
            output[kept++] = input[i];
        }
    }
    return kept;
}

} // namespace dpo
