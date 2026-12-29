// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace beam_search {

using Token = std::uint32_t;
using HypId = std::uint32_t;

struct Config {
    std::uint32_t beam_width;
    std::uint32_t max_steps;
    std::uint32_t max_finished;
    Token eos_token;
    double alpha = 0.0;
    std::uint32_t no_repeat_ngram_size = 0;
};

struct Candidate {
    Token token;
    float log_prob;
};

struct Hypothesis {
    HypId id;
    std::uint32_t length;  // Includes EOS for finished hypotheses.
    double log_prob;       // Cumulative, before length normalization.
    double score;
};

struct StepResult {
    // Each new live slot b extends old live slot parent_beam_idx[b].
    std::span<const std::uint32_t> parent_beam_idx;
    std::span<const Token> next_token;
};

// Construction reserves all storage. Views last until the next step or reset.
// IDs (including those of pruned prefixes) remain valid until reset.
class BeamSearchState {
public:
    explicit BeamSearchState(Config config);
    BeamSearchState(const BeamSearchState&) = delete;
    BeamSearchState& operator=(const BeamSearchState&) = delete;

    void reset() noexcept;
    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] std::uint32_t steps() const noexcept { return steps_; }
    [[nodiscard]] std::span<const Hypothesis> live() const noexcept;
    [[nodiscard]] std::span<const Hypothesis> finished() const noexcept;
    [[nodiscard]] bool should_stop() const noexcept;

    // Row-major inputs with live().size() or beam_width rows. Negative infinity
    // masks a token. Invalid shapes, NaN and positive scores throw invalid_argument.
    StepResult step(std::span<const float> log_probs, std::size_t vocab_size);
    // Up to 2 * beam_width candidates per row, in any order. Duplicates use max.
    StepResult step_topk(std::span<const Candidate> rows, std::size_t k);

    // Returns the number of tokens written. Throws out_of_range for an unknown
    // ID or length_error if the output is too small, without writing a prefix.
    std::size_t reconstruct_sequence(HypId hyp_id, std::span<Token> out_tokens) const;

private:
    struct Node {
        HypId parent;
        Token token;
        std::uint32_t length;
    };
    struct Extension {
        double log_prob;
        std::uint32_t parent_beam;
        Token token;
        HypId parent_id;
    };

    template<class Entry>
    StepResult expand(std::span<const Entry> rows, std::size_t stride);
    std::span<const Token> blocked_tokens(HypId parent) noexcept;
    Hypothesis append(HypId parent, Token token, double log_prob) noexcept;
    void finish(HypId parent, double log_prob) noexcept;

    const Config config_;
    std::vector<double> penalties_;
    std::vector<Node> nodes_;
    std::vector<Hypothesis> live_;
    std::vector<Hypothesis> finished_;
    std::vector<Extension> heap_;
    std::vector<double> eos_scores_;
    std::vector<Candidate> row_;
    std::vector<Token> blocked_;
    std::vector<std::uint32_t> parents_;
    std::vector<Token> tokens_;
    std::uint32_t steps_ = 0;
    std::uint32_t node_count_ = 0;
    std::uint32_t live_count_ = 0;
    std::uint32_t finished_count_ = 0;
};

}  // namespace beam_search
