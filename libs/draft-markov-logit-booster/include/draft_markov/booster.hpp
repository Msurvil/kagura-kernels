#pragma once

#include "draft_markov/counter.hpp"

namespace draft_markov {

struct Features {
    bool bigram_hit;
    bool trigram_hit;
    double entropy_drop;     // Entropy before minus after, in nats.
    double top1_margin_gain; // Change in the gap between the two largest probabilities.
};

enum class Backend { automatic, scalar };

struct BoosterConfig {
    float beta = 0.25f;
    float learning_rate = 0.01f;
    float max_beta = 2.0f;
    Backend backend = Backend::automatic;
};

class LogitBooster {
public:
    explicit LogitBooster(BoosterConfig config = {});
    float beta() const noexcept { return config_.beta; }
    bool uses_avx2() const noexcept { return avx2_; }

    // Empty ids means full vocabulary. Otherwise each position maps to a unique token.
    // Invalid shapes, ids or logits return false without modifying the output.
    bool add_bias(std::span<float> logits, const SparseBias& bias,
                  std::span<const Token> ids = {}) const noexcept;

    // Output and input may coincide or be disjoint. Negative infinity masks a token.
    bool boost(std::span<const float> logits, std::span<float> probabilities,
               const SparseBias& bias, Features* features = nullptr,
               std::span<const Token> ids = {}) const noexcept;

    // Supply the snapshot and probabilities from the prediction before accepting target.
    bool learn(const SparseBias& bias, std::span<const float> probabilities,
               Token target, std::span<const Token> ids = {}) noexcept;

private:
    BoosterConfig config_;
    bool avx2_;
};

} // namespace draft_markov
