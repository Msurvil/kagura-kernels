#include "spec_suffix/hybrid_draft_router.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace spec_suffix {
namespace {

double ratio(std::uint64_t n, std::uint64_t d) noexcept {
    return d ? static_cast<double>(n) / static_cast<double>(d) : 0.0;
}

void account(SourceStats& stats, std::size_t proposed, std::size_t accepted) noexcept {
    if (proposed) {
        ++stats.rounds;
        stats.proposed += proposed;
        stats.accepted += accepted;
    }
}

double confidence(const SuffixMatch& match) noexcept {
    const auto length = static_cast<double>(match.match_len);
    const auto frequency = static_cast<double>(match.frequency);
    return (length / (length + 1.0)) * (frequency / (frequency + 1.0));
}

} // namespace

double SourceStats::mean_accepted() const noexcept { return ratio(accepted, rounds); }
double Telemetry::suffix_hit_ratio() const noexcept { return ratio(suffix.rounds, rounds); }
double Telemetry::effective_tokens_per_second() const noexcept {
    return elapsed_us > 0.0 ? 1.0e6 * static_cast<double>(emitted) / elapsed_us : 0.0;
}

HybridDraftRouter::HybridDraftRouter(RouterConfig config, NeuralDrafter neural)
    : config_(config), neural_(std::move(neural)) {
    if (!neural_ || !config.min_match_len || config.max_match_len < config.min_match_len ||
        !(config.min_confidence >= 0.0 && config.min_confidence <= 1.0) ||
        !std::isfinite(config.neural_us_per_token) || config.neural_us_per_token < 0.0) {
        throw std::invalid_argument("invalid router configuration or missing neural drafter");
    }
}

Draft HybridDraftRouter::draft(const SuffixAutomaton& index, std::span<const Token> context,
                               std::span<Token> output) {
    if (stage_ != Stage::idle) {
        throw std::logic_error("finish the pending draft before requesting another");
    }
    start_ = Clock::now();
    const auto window = context.last((std::min)(context.size(), config_.max_match_len));
    const auto match = index.query(window, output.size());
    const double score = confidence(match);
    const bool hit = match.match_len >= config_.min_match_len && score >= config_.min_confidence;

    const std::size_t suffix = hit ? match.tokens.size() : 0;
    if (suffix) {
        std::copy_n(match.tokens.begin(), suffix, output.begin());
    }

    std::size_t neural = 0;
    if (suffix < output.size() && (!hit || config_.blend)) {
        const auto remaining = output.subspan(suffix);
        stage_ = Stage::callback;
        try {
            neural = neural_(context, output.first(suffix), remaining);
        } catch (...) {
            stage_ = Stage::idle;
            throw;
        }
        stage_ = Stage::idle;
        if (neural > remaining.size()) {
            throw std::length_error("neural drafter reported more tokens than the available space");
        }
    }

    Source source = Source::none;
    if (suffix) {
        source = neural ? Source::blended : Source::suffix;
    } else if (neural) {
        source = Source::neural;
    }
    requested_ = output.size();
    proposed_ = suffix + neural;
    suffix_count_ = suffix;
    draft_us_ = std::chrono::duration<double, std::micro>(Clock::now() - start_).count();
    stage_ = Stage::verifying;
    return {output.first(proposed_), suffix, match.match_len, match.frequency, score, draft_us_, source};
}

void HybridDraftRouter::finish(std::size_t accepted, std::size_t emitted) {
    if (stage_ != Stage::verifying) {
        throw std::logic_error("no pending draft");
    }
    if (accepted > proposed_ || emitted < accepted) {
        throw std::invalid_argument("accepted count exceeds proposed or emitted count");
    }
    totals_.elapsed_us += std::chrono::duration<double, std::micro>(Clock::now() - start_).count();
    totals_.draft_us += draft_us_;
    totals_.emitted += emitted;
    ++totals_.rounds;
    if (config_.neural_us_per_token > 0.0) {
        totals_.saved_us += config_.neural_us_per_token * static_cast<double>(requested_) - draft_us_;
    }
    const auto accepted_suffix = (std::min)(accepted, suffix_count_);
    account(totals_.suffix, suffix_count_, accepted_suffix);
    account(totals_.neural, proposed_ - suffix_count_, accepted - accepted_suffix);
    stage_ = Stage::idle;
}

} // namespace spec_suffix
