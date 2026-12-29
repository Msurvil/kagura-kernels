#include "token_heal/reconciler.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace token_heal {
namespace {

std::size_t checked_sum(std::size_t a, std::size_t b) {
    if (b > (std::numeric_limits<std::size_t>::max)() - a) {
        throw std::length_error("Byte or token count overflow");
    }
    return a + b;
}

} // namespace

SpeculativeHealReconciler::SpeculativeHealReconciler(const Vocabulary& vocabulary,
                                                     std::size_t max_window_bytes,
                                                     std::size_t max_tokens)
    : vocab_(vocabulary),
      window_(max_window_bytes, '\0'),
      next_(max_window_bytes),
      mask_(vocabulary.mask_words()),
      tokens_(max_tokens),
      previous_tokens_(max_tokens),
      offsets_(checked_sum(max_tokens, 1)),
      boundaries_(checked_sum(max_tokens, 1)) {}

void SpeculativeHealReconciler::append_bytes(std::string_view bytes) {
    if (bytes.size() > window_.size() - used_) {
        throw std::length_error("Healing window exceeds byte capacity");
    }
    if (!bytes.empty()) {
        std::copy_n(bytes.data(), bytes.size(), window_.data() + used_);
        used_ += bytes.size();
    }
}

void SpeculativeHealReconciler::emit(TokenId id) {
    if (count_ == tokens_.size()) {
        throw std::length_error("Reconciled sequence exceeds token capacity");
    }
    offsets_[count_ + 1] = checked_sum(offsets_[count_], vocab_.piece(id).size());
    tokens_[count_++] = id;
}

void SpeculativeHealReconciler::begin(Tokens prompt, Tokens draft, std::size_t rewind) {
    has_match_ = false;
    if (rewind > 2 || rewind > prompt.size()) {
        throw std::invalid_argument("Rewind must cover 0, 1 or 2 available prompt tokens");
    }
    if (prompt.size() > tokens_.size() || draft.size() > tokens_.size()) {
        throw std::length_error("Input exceeds token capacity");
    }
    // Preserve borrowed token inputs through the final rollback comparison.
    tokens_.swap(previous_tokens_);
    used_ = 0;
    count_ = 0;
    offsets_[0] = 0;
    kept_ = prompt.size() - rewind;
    for (auto id : prompt.first(kept_)) {
        emit(id);
    }
    for (auto id : prompt.last(rewind)) {
        append_bytes(vocab_.piece(id));
    }
    prefix_size_ = used_;
    for (auto id : draft) {
        (void)vocab_.piece(id);
    }
}

HealingPrefix SpeculativeHealReconciler::prepare(Tokens prompt, std::size_t rewind) {
    begin(prompt, {}, rewind);
    const std::string_view prefix{window_.data(), prefix_size_};
    vocab_.write_prefix_mask(prefix, mask_);
    return {kept_, prefix, mask_};
}

std::optional<Reconciliation> SpeculativeHealReconciler::heal(Tokens prompt, Tokens draft,
                                                              std::size_t rewind) {
    begin(prompt, draft, rewind);
    for (auto id : draft) {
        append_bytes(vocab_.piece(id));
    }
    return segment(prompt, draft);
}

std::optional<Reconciliation> SpeculativeHealReconciler::reconcile(
    Tokens prompt, Tokens draft, std::string_view verified_suffix, std::size_t rewind) {
    begin(prompt, draft, rewind);
    append_bytes(verified_suffix);
    return segment(prompt, draft);
}

std::optional<Reconciliation> SpeculativeHealReconciler::verify(
    Tokens prompt, Tokens draft, Tokens verified_window, std::size_t rewind) {
    begin(prompt, draft, rewind);
    const std::string_view prefix{window_.data(), prefix_size_};
    if (!prefix.empty() &&
        (verified_window.empty() || !vocab_.piece(verified_window.front()).starts_with(prefix))) {
        return std::nullopt;
    }
    used_ = 0;
    for (auto id : verified_window) {
        append_bytes(vocab_.piece(id));
        emit(id);
    }
    build_paths();
    return align(prompt, draft);
}

// Scan one path through the trie. A terminal is usable only if it reaches a
// suffix that can be encoded all the way to the end of the verified window.
TokenId SpeculativeHealReconciler::candidates(std::size_t start, std::span<MaskWord> mask) const {
    TokenId best = Vocabulary::missing;
    Vocabulary::Index node = 0;
    if (!mask.empty() && start >= prefix_size_) {
        Vocabulary::mark(mask, vocab_.terminals(node));
    }
    for (auto end = start; end < used_;) {
        node = vocab_.child(node, static_cast<unsigned char>(window_[end++]));
        if (node == Vocabulary::missing) {
            break;
        }
        if (end < prefix_size_ || (end < used_ && next_[end] == Vocabulary::missing)) {
            continue;
        }
        const auto ids = vocab_.terminals(node);
        if (!ids.empty()) {
            best = ids.front();
            if (!mask.empty()) {
                Vocabulary::mark(mask, ids);
            }
        }
    }
    return best;
}

void SpeculativeHealReconciler::build_paths() {
    // No legal path can start a second token inside the required prefix.
    for (auto i = used_; i > prefix_size_;) {
        --i;
        next_[i] = candidates(i, {});
    }
    if (prefix_size_ != 0) {
        next_[0] = candidates(0, {});
    }
}

std::optional<Reconciliation> SpeculativeHealReconciler::segment(Tokens prompt, Tokens draft) {
    build_paths();
    if (used_ != 0 && next_[0] == Vocabulary::missing) {
        return std::nullopt;
    }
    for (std::size_t start = 0; start < used_;) {
        const auto id = next_[start];
        emit(id);
        start += vocab_.piece(id).size();
    }
    return align(prompt, draft);
}

Reconciliation SpeculativeHealReconciler::align(Tokens prompt, Tokens draft) {
    // A cached token is reusable only while IDs agree, even if bytes still match.
    auto rollback = kept_;
    while (rollback < count_) {
        if (rollback < prompt.size()) {
            if (tokens_[rollback] != prompt[rollback]) {
                break;
            }
        } else {
            const auto i = rollback - prompt.size();
            if (i >= draft.size() || tokens_[rollback] != draft[i]) {
                break;
            }
        }
        ++rollback;
    }

    const auto seam = checked_sum(offsets_[kept_], prefix_size_);
    const auto suffix = std::string_view{window_}.substr(prefix_size_, used_ - prefix_size_);
    std::size_t cursor = kept_;
    std::size_t matched = 0;
    std::size_t draft_bytes = 0;
    std::size_t complete = 0;
    for (std::size_t step = 0; step <= draft.size(); ++step) {
        if (step != 0) {
            const auto piece = vocab_.piece(draft[step - 1]);
            if (matched == draft_bytes) {
                for (char byte : piece) {
                    if (matched == suffix.size() || suffix[matched] != byte) {
                        break;
                    }
                    ++matched;
                }
            }
            draft_bytes = checked_sum(draft_bytes, piece.size());
        }
        const auto offset = checked_sum(seam, draft_bytes);
        if (matched != draft_bytes) {
            boundaries_[step] = {offset, DraftBoundary::unmatched, 0};
            continue;
        }
        complete = step;
        // Right bias skips zero-length pieces at an exact boundary.
        while (cursor < count_ && offsets_[cursor + 1] <= offset) {
            ++cursor;
        }
        boundaries_[step] = {offset, cursor, offset - offsets_[cursor]};
    }
    has_match_ = true;
    return {Tokens{tokens_}.first(count_),
            std::span<const std::size_t>{offsets_}.first(count_ + 1),
            std::span<const DraftBoundary>{boundaries_}.first(draft.size() + 1),
            kept_, rollback, matched, complete, matched == draft_bytes && matched == suffix.size()};
}

void SpeculativeHealReconciler::write_step_mask(std::size_t step, std::span<MaskWord> out) const {
    if (!has_match_ || step >= count_ - kept_) {
        throw std::out_of_range("No such verified window step");
    }
    vocab_.clear_mask(out);
    const auto start = offsets_[kept_ + step] - offsets_[kept_];
    (void)candidates(start, out);
}

} // namespace token_heal
