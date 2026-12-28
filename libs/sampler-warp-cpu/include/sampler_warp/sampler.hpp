// SPDX-License-Identifier: MIT
#pragma once

#include "sampler_warp/philox.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace sampler_warp {

using TokenId = std::uint32_t;
inline constexpr TokenId invalid_token = std::numeric_limits<TokenId>::max();

struct Sample {
    TokenId token_id = invalid_token;
    double probability = 0.0;
    double logprob = -std::numeric_limits<double>::infinity();
};

struct Candidate {
    TokenId token_id;
    double logit;
};

struct Penalties {
    double repetition_penalty = 1.0;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    std::size_t window = 64;
};

struct DryPenalty {
    double multiplier = 0.0;
    double base = 1.75;
    std::size_t allowed_length = 2;
    std::size_t window = 512;
};

struct SamplingParams {
    Penalties penalties;
    DryPenalty dry;
    double temperature = 1.0;
    std::size_t top_k = 0;
    double top_p = 1.0;
    double min_p = 0.0;
    double typical_p = 1.0;
    double xtc_probability = 0.0;
    double xtc_threshold = 0.1;
};

class SamplerWorkspace {
public:
    // Allocate all scratch here. Each concurrent caller needs its own workspace.
    explicit SamplerWorkspace(std::size_t vocab_size);

    // History is in chronological order. An empty or fully masked input, or one
    // larger than the workspace, returns the default invalid Sample.
    [[nodiscard]] Sample sample(std::span<const float> logits, std::span<const TokenId> history,
                                const SamplingParams& params, Philox& rng) noexcept;

    // For a custom order, call reset, the desired stages, then draw.
    [[nodiscard]] bool reset(std::span<const float> logits) noexcept;
    void penalties(std::span<const TokenId> history, const Penalties& params) noexcept;
    void dry(std::span<const TokenId> history, const DryPenalty& params) noexcept;
    void temperature(double value) noexcept;
    void top_k(std::size_t k) noexcept;
    void top_p(double p) noexcept;
    void min_p(double p) noexcept;
    void typical_p(double p) noexcept;
    void xtc(double probability, double threshold, Philox& rng) noexcept;
    [[nodiscard]] Sample draw(Philox& rng) noexcept;

    [[nodiscard]] std::span<const Candidate> candidates() const noexcept {
        return {items_.data(), size_};
    }

private:
    [[nodiscard]] const Candidate& best() const noexcept;
    void rank() noexcept;
    void softmax() noexcept;
    void retain_mass(double fraction) noexcept;

    std::vector<Candidate> items_;
    std::vector<double> weights_; // max-shifted softmax numerators, indexed by token ID
    std::vector<std::size_t> counts_;
    std::vector<std::size_t> matches_; // prefix matches in reversed DRY history
    std::size_t size_ = 0;
    double mass_ = 0.0; // zero invalidates cached weights
    bool ranked_ = false;
};

} // namespace sampler_warp
