#pragma once

#include <dpo/reward.hpp>

#include <cmath>
#include <functional>
#include <stdexcept>

namespace dpo::detail {

inline void validate(RewardConfig config) {
    if (!(config.beta > 0.0) || !std::isfinite(config.beta) ||
        !std::isfinite(config.length_penalty)) {
        throw std::invalid_argument("Expected finite positive beta and finite length penalty");
    }
}

inline void validate(const PreferencePair& p) {
    if (!std::isfinite(p.chosen_score) || !std::isfinite(p.rejected_score) ||
        !std::isfinite(p.logp_chosen) || !std::isfinite(p.logp_rejected) ||
        !std::isfinite(p.ref_logp_chosen) || !std::isfinite(p.ref_logp_rejected)) {
        throw std::invalid_argument("Non-finite preference data");
    }
}

inline void check_output(std::span<const PreferencePair> input,
                         std::span<PreferencePair> output) {
    if (output.size() < input.size()) {
        throw std::length_error("Selection buffer is shorter than input");
    }
    const std::less<const PreferencePair*> before;
    if (!input.empty() && before(input.data(), output.data()) &&
        before(output.data(), input.data() + input.size())) {
        throw std::invalid_argument("Output would overwrite unread pairs");
    }
}

// Fixed unsigned arithmetic keeps ordering independent of standard library RNG choices.
constexpr std::uint64_t mix(std::uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr std::uint64_t key(std::uint64_t seed, std::uint64_t value) noexcept {
    return mix(mix(seed + 0x9e3779b97f4a7c15ULL) ^ value);
}

} // namespace dpo::detail
