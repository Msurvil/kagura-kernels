#pragma once

#include <dsna/suffix_index.hpp>

namespace dsna {

// The caller owns the model state at the current context. Generate after
// prefix into output, returning the number written. Do not commit speculative
// tokens to the caller's context until the target has verified them.
class DraftSource {
public:
    virtual ~DraftSource() = default;
    virtual std::size_t generate(std::span<const Token> prefix,
                                 std::span<Token> output) noexcept = 0;
};

enum class Mode { SuffixOnly, NeuralOnly, HybridStitch };

struct Costs {
    double verify_ns = 40000;
    double draft_call_ns = 2500;
    double draft_token_ns = 2000;
    double extra_branch_ns = 5000;

    [[nodiscard]] double draft_ns(std::size_t requested) const noexcept {
        return requested == 0 ? 0.0 : draft_call_ns + draft_token_ns * static_cast<double>(requested);
    }
};

struct Proposal {
    Mode mode{Mode::SuffixOnly};
    TokenBlock primary{};
    Candidate suffix{}; // Retained even on a neural win for learning from the target.
    std::size_t suffix_prefix{};
    std::size_t requested{};
    std::size_t draft_requested{};
    std::size_t draft_written{};
    double neural_conf{};
    double expected_accepted{};
    bool two_branches{};

    [[nodiscard]] std::span<const Token> alternate() const noexcept {
        return two_branches ? suffix.tokens.view() : std::span<const Token>{};
    }

    // If a shorter root draft agreed with a longer suffix, its tokens are
    // still present at the start of the retained path.
    [[nodiscard]] std::span<const Token> root_draft() const noexcept {
        if (mode == Mode::HybridStitch && !two_branches) {
            return {};
        }
        return primary.view().first(std::min(primary.view().size(), draft_written));
    }
};

struct Outcome {
    std::size_t accepted{};
    std::size_t suffix_accepted{};
    std::size_t neural_accepted{};
    bool chose_alternate{};
};

struct Telemetry {
    std::uint64_t steps{};
    std::uint64_t suffix_accepted{};
    std::uint64_t neural_accepted{};
    std::uint64_t hybrid_stitched_tokens{};
    std::uint64_t tree_steps{};
    std::uint64_t alternate_wins{};
    std::uint64_t neural_calls{};
    std::uint64_t neural_calls_avoided{};
    std::uint64_t suffix_observations{};
    std::uint64_t neural_observations{};
    std::uint64_t counterfactual_suffix_accepted{};
    std::uint64_t counterfactual_neural_accepted{};
    double net_latency_saved_ns{};
};

struct Rates {
    double suffix{};
    double neural{};
    std::size_t suffix_trials{};
    std::size_t neural_trials{};
};

class ProposalArbiter {
public:
    explicit ProposalArbiter(Costs costs = {}) noexcept;

    // Confidence is a cheap hint available before drafting. k is capped at
    // max_draft. A zero request returns an empty proposal without calling out.
    [[nodiscard]] Proposal propose(std::span<const Candidate> matches, std::size_t k,
                                   double neural_conf, DraftSource& draft) const noexcept;

    // Supply target tokens from the proposal root, including the correction
    // on rejection. An optional independent root draft is for telemetry only.
    Outcome observe(const Proposal& proposal, std::span<const Token> verified,
                    std::span<const Token> shadow_neural = {}, double overhead_ns = 0) noexcept;

    [[nodiscard]] Rates rates(const Candidate& candidate, double neural_conf,
                              std::size_t offset = 0) const noexcept;
    [[nodiscard]] const Telemetry& telemetry() const noexcept { return telemetry_; }
    [[nodiscard]] const Costs& costs() const noexcept { return costs_; }
    void reset() noexcept;

private:
    struct Counter {
        std::uint16_t hits{};
        std::uint16_t trials{};
        [[nodiscard]] double mean(double prior) const noexcept;
        void record(bool success) noexcept;
    };

    using History = std::array<Counter, max_draft>;
    struct Cell {
        History suffix{};
        History neural{};
    };

    static constexpr std::size_t bins = 8;
    using Table = std::array<std::array<Cell, bins>, max_match + 1>;
    static std::size_t bin(double confidence) noexcept;
    static void learn(History& history, std::span<const Token> attempted,
                      std::span<const Token> truth) noexcept;

    Costs costs_;
    Table table_{};
    Telemetry telemetry_{};
};

} // namespace dsna
