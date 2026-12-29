#pragma once

#include <spec_draft/early_stop_gate.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace replay {

using spec_draft::Policy;

enum class Profile { prose, code, random_entropy };

struct Strategy {
    const char* name;
    std::size_t fixed_k; // Zero selects the adaptive gate.
    Policy policy;
};

inline constexpr std::array strategies{
    Strategy{"fixed-2", 2, Policy::confidence},
    Strategy{"fixed-3", 3, Policy::confidence},
    Strategy{"fixed-4", 4, Policy::confidence},
    Strategy{"fixed-5", 5, Policy::confidence},
    Strategy{"confidence", 0, Policy::confidence},
    Strategy{"gain", 0, Policy::expected_gain},
    Strategy{"ewma", 0, Policy::ewma}
};
inline constexpr std::size_t max_k = 5;
inline constexpr std::size_t base_passes = 8;

struct Token {
    std::array<float, 8> probabilities;
    bool accepted;
};

// Index both confidence and the verifier draw by absolute output position.
// Thus a change of policy never changes the underlying stream of draws.
inline std::vector<Token> make_trace(Profile profile, std::size_t output_tokens, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto unit = [&]() { return static_cast<double>(rng()) / 4294967296.0; };
    std::vector<Token> trace(output_tokens + max_k);
    std::size_t remaining = 0;
    bool easy = false;
    const bool code = profile == Profile::code;
    for (auto& token : trace) {
        if (profile != Profile::random_entropy) {
            if (remaining == 0) {
                easy = !easy;
                if (easy) {
                    remaining = code ? 24 + rng() % 65 : 10 + rng() % 45;
                } else {
                    remaining = code ? 3 + rng() % 10 : 6 + rng() % 19;
                }
            }
            --remaining;
        }
        const double p = easy ? (code ? 0.97 + 0.029 * unit() : 0.93 + 0.06 * unit())
                              : 0.13 + 0.30 * unit();
        token.probabilities.fill(static_cast<float>((1.0 - p) / 7.0));
        token.probabilities[0] = static_cast<float>(p);
        // Prose is slightly overconfident. Code has a smaller bias in the other direction.
        const double target = p + (profile == Profile::prose ? -0.025 : code ? 0.005 : 0.0);
        token.accepted = unit() < std::min(1.0, target);
    }
    return trace;
}

struct Stats {
    std::size_t rounds = 0;
    std::size_t drafts = 0;
    std::size_t accepted = 0;
    spec_draft::Calibration calibration{};

    // Each proposed token incurs one draft and one verification pass.
    [[nodiscard]] std::size_t passes() const noexcept {
        return base_passes * rounds + 2 * drafts;
    }
};

template<class Work>
Stats run(std::span<const Token> trace, std::size_t output_tokens, Strategy strategy, Work& work) {
    spec_draft::GateConfig config;
    config.policy = strategy.policy;
    config.k_max = max_k;
    spec_draft::EarlyStopGate gate(config);
    Stats stats;
    std::size_t position = 0;
    while (position < output_tokens) {
        std::size_t k = 0;
        do {
            const auto& token = trace[position + k++];
            work.draft(token);
            if (strategy.fixed_k == 0) {
                const auto decision = gate.step(token.probabilities);
                if (!decision) {
                    throw std::logic_error("Invalid replay step");
                }
                if (decision->stop()) {
                    break;
                }
            }
        } while (k != strategy.fixed_k);

        work.verify(k);
        std::size_t accepted = 0;
        while (accepted < k && trace[position + accepted].accepted) {
            ++accepted;
        }
        if (strategy.fixed_k == 0 && !gate.verify(accepted)) {
            throw std::logic_error("Invalid replay feedback");
        }
        ++stats.rounds;
        stats.drafts += k;
        stats.accepted += accepted;
        // Each round emits one correction or bonus token in addition to the prefix.
        position += accepted + 1;
    }
    stats.calibration = gate.calibration();
    return stats;
}

} // namespace replay
