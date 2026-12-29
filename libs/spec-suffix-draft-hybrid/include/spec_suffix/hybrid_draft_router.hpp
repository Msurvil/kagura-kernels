#pragma once

#include "spec_suffix/suffix_automaton.hpp"

#include <chrono>
#include <functional>

namespace spec_suffix {

// Return the number of tokens written. The prefix is already in the draft
// and follows the supplied context. All three spans are borrowed for this call.
using NeuralDrafter = std::function<std::size_t(std::span<const Token> context,
                                                std::span<const Token> prefix,
                                                std::span<Token> output)>;

struct RouterConfig {
    std::size_t min_match_len{4};
    std::size_t max_match_len{64};
    double min_confidence{0.4};
    bool blend{false};
    double neural_us_per_token{0.0};
};

enum class Source { none, suffix, neural, blended };

struct Draft {
    std::span<const Token> tokens{};
    std::size_t suffix_tokens{};
    std::size_t match_len{};
    std::size_t frequency{};
    double confidence{};
    double draft_us{};
    Source source{Source::none};
};

struct SourceStats {
    std::uint64_t rounds{};
    std::uint64_t proposed{};
    std::uint64_t accepted{};

    [[nodiscard]] double mean_accepted() const noexcept;
};

struct Telemetry {
    std::uint64_t rounds{};
    SourceStats suffix{};
    SourceStats neural{};
    std::uint64_t emitted{};
    double draft_us{};
    double elapsed_us{};
    double saved_us{};

    [[nodiscard]] double suffix_hit_ratio() const noexcept;
    [[nodiscard]] double effective_tokens_per_second() const noexcept;
};

class HybridDraftRouter {
public:
    HybridDraftRouter(RouterConfig config, NeuralDrafter neural);

    // Output must be disjoint from context and the index. Finish each round
    // before starting another. The caller owns output and updates the index.
    [[nodiscard]] Draft draft(const SuffixAutomaton& index, std::span<const Token> context,
                              std::span<Token> output);
    [[nodiscard]] Draft draft(const SuffixAutomaton& index, std::span<Token> output) {
        return draft(index, index.history(), output);
    }

    // Accepted tokens form a prefix. Emitted includes verifier tokens, if any.
    void finish(std::size_t accepted, std::size_t emitted);
    [[nodiscard]] const Telemetry& telemetry() const noexcept { return totals_; }

private:
    using Clock = std::chrono::steady_clock;
    enum class Stage { idle, callback, verifying };

    RouterConfig config_;
    NeuralDrafter neural_;
    Telemetry totals_{};
    Clock::time_point start_{};
    Stage stage_{Stage::idle};
    std::size_t requested_{};
    std::size_t proposed_{};
    std::size_t suffix_count_{};
    double draft_us_{};
};

} // namespace spec_suffix
