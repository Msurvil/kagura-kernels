// SPDX-License-Identifier: MIT
#include "beam_search_trie_cpu/beam_search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace beam_search {
namespace {

constexpr double masked = -std::numeric_limits<double>::infinity();

double penalty(std::uint32_t length, double alpha) noexcept {
    return std::pow((5.0 + length) / 6.0, alpha);
}

float checked(float log_prob) {
    if (!(log_prob <= 0.0f)) {
        throw std::invalid_argument("log probabilities must be nonpositive");
    }
    return log_prob;
}

Config validate(Config config) {
    if (!config.beam_width || !config.max_steps || !config.max_finished) {
        throw std::invalid_argument("beam search capacities must be positive");
    }
    // At most B live nodes and B EOS nodes per step, plus the root.
    if (config.beam_width > (std::numeric_limits<HypId>::max() - 1) / 2 / config.max_steps) {
        throw std::invalid_argument("beam search node capacity exceeds 32 bits");
    }
    if (!std::isfinite(config.alpha) || config.alpha < 0.0 ||
        !std::isfinite(penalty(config.max_steps, config.alpha))) {
        throw std::invalid_argument("invalid length penalty");
    }
    return config;
}

}  // namespace

BeamSearchState::BeamSearchState(Config config)
    : config_(validate(config)),
      penalties_(1 + config.max_steps),
      nodes_(1 + 2 * config.beam_width * config.max_steps),
      live_(config.beam_width),
      finished_(config.max_finished),
      heap_(config.beam_width),
      eos_scores_(config.beam_width),
      row_(2 * config.beam_width),
      blocked_(config.no_repeat_ngram_size && config.no_repeat_ngram_size < config.max_steps
                   ? config.max_steps : 0),
      parents_(config.beam_width),
      tokens_(config.beam_width) {
    for (std::uint32_t length = 1; length <= config.max_steps; ++length) {
        penalties_[length] = penalty(length, config.alpha);
    }
    reset();
}

void BeamSearchState::reset() noexcept {
    steps_ = 0;
    node_count_ = 1;
    live_count_ = 1;
    finished_count_ = 0;
    nodes_[0] = {0, 0, 0};
    live_[0] = {0, 0, 0.0, 0.0};
}

std::span<const Hypothesis> BeamSearchState::live() const noexcept {
    return {live_.data(), live_count_};
}

std::span<const Hypothesis> BeamSearchState::finished() const noexcept {
    return {finished_.data(), finished_count_};
}

bool BeamSearchState::should_stop() const noexcept {
    if (steps_ == config_.max_steps || live_count_ == 0) {
        return true;
    }
    // Future log probabilities can only decrease. The longest allowed length
    // gives the most generous denominator. Earlier completions win exact ties.
    return finished_count_ == config_.max_finished &&
           finished_[finished_count_ - 1].score >= live_[0].log_prob / penalties_.back();
}

std::size_t BeamSearchState::reconstruct_sequence(HypId id, std::span<Token> out) const {
    if (id >= node_count_) {
        throw std::out_of_range("unknown hypothesis");
    }
    const auto length = nodes_[id].length;
    if (out.size() < length) {
        throw std::length_error("token buffer too small");
    }
    for (auto i = length; i != 0; --i) {
        out[i - 1] = nodes_[id].token;
        id = nodes_[id].parent;
    }
    return length;
}

std::span<const Token> BeamSearchState::blocked_tokens(HypId parent) noexcept {
    const auto n = config_.no_repeat_ngram_size;
    if (!n || steps_ < n) {
        return {};
    }
    // For each earlier n-gram, compare its first n-1 tokens backwards with
    // the current suffix. A match forbids its final token, including overlaps.
    std::size_t count = 0;
    for (auto end = parent; nodes_[end].length >= n; end = nodes_[end].parent) {
        auto prior = nodes_[end].parent;
        auto suffix = parent;
        std::uint32_t matched = 0;
        while (matched < n - 1 && nodes_[prior].token == nodes_[suffix].token) {
            prior = nodes_[prior].parent;
            suffix = nodes_[suffix].parent;
            ++matched;
        }
        if (matched == n - 1) {
            blocked_[count++] = nodes_[end].token;
        }
    }
    // Candidates arrive in token order. A sorted blocklist lets us traverse
    // it once even for long unigram histories and a dense vocabulary.
    std::sort(blocked_.data(), blocked_.data() + count);
    return {blocked_.data(), count};
}

Hypothesis BeamSearchState::append(HypId parent, Token token, double log_prob) noexcept {
    const HypId id = node_count_++;
    nodes_[id] = {parent, token, steps_};
    return {id, steps_, log_prob, log_prob / penalties_[steps_]};
}

void BeamSearchState::finish(HypId parent, double log_prob) noexcept {
    const double score = log_prob / penalties_[steps_];
    if (finished_count_ == config_.max_finished && score <= finished_.back().score) {
        return;
    }
    // Insert after ties. Processing earlier steps and lower parent slots first
    // makes the tie order stable without a separate timestamp.
    auto* first = finished_.data();
    auto* pos = std::upper_bound(first, first + finished_count_, score,
                                 [](double s, const Hypothesis& h) { return s > h.score; });
    if (finished_count_ < config_.max_finished) {
        ++finished_count_;
    }
    std::move_backward(pos, first + finished_count_ - 1, first + finished_count_);
    *pos = append(parent, config_.eos_token, log_prob);
}

StepResult BeamSearchState::step(std::span<const float> log_probs, std::size_t vocab_size) {
    return expand(log_probs, vocab_size);
}

StepResult BeamSearchState::step_topk(std::span<const Candidate> rows, std::size_t k) {
    return expand(rows, k);
}

template<class Entry>
StepResult BeamSearchState::expand(std::span<const Entry> rows, std::size_t stride) {
    if (should_stop()) {
        return {};
    }
    const auto width = config_.beam_width;
    if (!stride || rows.size() % stride ||
        (rows.size() / stride != live_count_ && rows.size() / stride != width)) {
        throw std::invalid_argument("expected one row per live beam or a full batch");
    }
    constexpr bool dense = std::is_same_v<Entry, float>;
    if constexpr (dense) {
        if (stride > std::numeric_limits<Token>::max() || config_.eos_token >= stride) {
            throw std::invalid_argument("invalid vocabulary size or EOS token");
        }
    } else if (stride > row_.size()) {
        throw std::invalid_argument("too many candidates per row");
    }

    // The heap root is the worst retained extension. All live extensions have
    // the same length, so ranking raw sums avoids per-token division.
    auto better = [](const Extension& a, const Extension& b) {
        if (a.log_prob != b.log_prob) {
            return a.log_prob > b.log_prob;
        }
        if (a.parent_beam != b.parent_beam) {
            return a.parent_beam < b.parent_beam;
        }
        return a.token < b.token;
    };
    auto* heap = heap_.data();
    std::uint32_t count = 0;
    double cutoff = masked;
    for (std::uint32_t b = 0; b < live_count_; ++b) {
        const auto parent = live_[b];
        auto blocked = blocked_tokens(parent.id);
        // In greedy mode compare local scores, including EOS, before adding
        // the common prefix. A large prefix could otherwise round away a gap.
        const double base = width == 1 ? 0.0 : parent.log_prob;
        eos_scores_[b] = masked;
        auto offer = [&](Token token, float log_prob) {
            const double sum = base + log_prob;
            if (width > 1 && token == config_.eos_token) {
                eos_scores_[b] = sum;
                return;
            }
            // Both paths visit (parent, token) in ascending order, so later
            // ties at the cutoff always lose. This also skips masked tokens.
            if (sum <= cutoff) {
                return;
            }
            while (!blocked.empty() && blocked.front() < token) {
                blocked = blocked.subspan(1);
            }
            if (!blocked.empty() && blocked.front() == token) {
                return;
            }
            if (count == width) {
                std::pop_heap(heap, heap + count, better);
                --count;
            }
            heap[count++] = {sum, b, token, parent.id};
            std::push_heap(heap, heap + count, better);
            if (count == width) {
                cutoff = heap[0].log_prob;
            }
        };

        const auto* row = rows.data() + b * stride;
        if constexpr (dense) {
            for (Token token = 0; token < stride; ++token) {
                offer(token, checked(row[token]));
            }
        } else {
            std::copy_n(row, stride, row_.data());
            std::sort(row_.data(), row_.data() + stride,
                      [](Candidate a, Candidate c) { return a.token < c.token; });
            for (std::size_t i = 0; i < stride;) {
                const Token token = row_[i].token;
                float best = checked(row_[i++].log_prob);
                while (i < stride && row_[i].token == token) {
                    best = std::max(best, checked(row_[i++].log_prob));
                }
                offer(token, best);
            }
        }
    }

    // Only scratch storage changed during validation. Publish the entire step
    // together, using saved parent IDs even when a live slot is overwritten.
    std::sort_heap(heap, heap + count, better);
    if (width == 1 && count) {
        heap[0].log_prob += live_[0].log_prob;
        if (heap[0].token == config_.eos_token) {
            eos_scores_[0] = heap[0].log_prob;
            count = 0;
        }
    }
    ++steps_;
    for (std::uint32_t b = 0; b < live_count_; ++b) {
        if (eos_scores_[b] != masked) {
            finish(live_[b].id, eos_scores_[b]);
        }
    }
    live_count_ = count;
    for (std::uint32_t b = 0; b < count; ++b) {
        const auto& next = heap[b];
        parents_[b] = next.parent_beam;
        tokens_[b] = next.token;
        live_[b] = append(next.parent_id, next.token, next.log_prob);
    }
    return {{parents_.data(), count}, {tokens_.data(), count}};
}

}  // namespace beam_search
