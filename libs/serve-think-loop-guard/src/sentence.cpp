#include "think_loop/loop_guard.hpp"

#include <algorithm>

namespace think_loop {

// Follow line prefixes across token boundaries. A token touching a recognized
// structured span is indivisible, so it breaks both detection histories.
bool LoopGuard::Layout::structured(std::string_view piece) noexcept {
    bool skip = fenced || prefix == Prefix::Structured;
    for (const char ch : piece) {
        if (ch == '\n' || ch == '\r') {
            prefix = Prefix::Start;
            continue;
        }
        const bool space = ch == ' ' || ch == '\t';
        const bool digit = ch >= '0' && ch <= '9';
        switch (prefix) {
        case Prefix::Start:
            if (space) {
                continue;
            }
            if (ch == '`') {
                ticks = 1;
                prefix = Prefix::Ticks;
            } else if (ch == '|' || ch == '{' || ch == '}') {
                prefix = Prefix::Structured;
            } else {
                prefix = digit ? Prefix::Number : Prefix::Text;
            }
            break;
        case Prefix::Ticks:
            if (ch != '`') {
                prefix = Prefix::Text;
            } else if (++ticks == 3) {
                fenced = !fenced;
                prefix = Prefix::Structured;
            }
            break;
        case Prefix::Number:
            if (!digit) {
                prefix = ch == '.' || ch == ')' ? Prefix::Marker : Prefix::Text;
            }
            break;
        case Prefix::Marker:
            prefix = space ? Prefix::Structured : Prefix::Text;
            break;
        case Prefix::Text:
        case Prefix::Structured:
            break;
        }
        skip = skip || prefix == Prefix::Structured || prefix == Prefix::Ticks;
    }
    return skip;
}

void LoopGuard::end_word() noexcept {
    if (in_word_) {
        if (current_.size < word_limit) {
            current_.words[current_.size++] = word_;
        } else {
            current_.size = word_limit + 1;
        }
        in_word_ = false;
        word_ = 0;
    }
}

bool LoopGuard::similar() const noexcept {
    // Allow one insertion, deletion or substitution relative to the first
    // sentence in a run. Comparing to the first avoids gradual topic drift.
    const Sentence* a = &current_;
    const Sentence* b = &reference_;
    if (a->size > b->size) {
        std::swap(a, b);
    }
    if (b->size - a->size > 1) {
        return false;
    }
    std::size_t i = 0;
    while (i < a->size && a->words[i] == b->words[i]) {
        ++i;
    }
    const auto offset = b->size - a->size;
    if (offset == 0) {
        ++i;
    }
    for (; i < a->size; ++i) {
        if (a->words[i] != b->words[i + offset]) {
            return false;
        }
    }
    return true;
}

bool LoopGuard::end_sentence() noexcept {
    end_word();
    if (current_.size == 0) {
        return false;
    }
    if (current_.size < 5 || current_.size > word_limit) {
        sentences_ = 0;
    } else if (sentences_ != 0 && similar()) {
        if (sentences_ < config_.sentence_repetitions) {
            ++sentences_;
        }
    } else {
        reference_.size = current_.size;
        std::copy_n(current_.words.begin(), current_.size, reference_.words.begin());
        sentences_ = 1;
    }
    current_.size = 0;
    return sentences_ != 0 && sentences_ == config_.sentence_repetitions;
}

bool LoopGuard::read_piece(std::string_view piece) noexcept {
    bool hit = false;
    for (const char raw : piece) {
        auto ch = static_cast<unsigned char>(raw);
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<unsigned char>(ch + ('a' - 'A'));
        }
        if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch >= 128) {
            word_ = word_ * 257 + ch;
            in_word_ = true;
        } else if (ch == '.' || ch == '!' || ch == '?' || ch == '\n' || ch == '\r') {
            hit = end_sentence() || hit;
        } else {
            end_word();
        }
    }
    return hit;
}

LoopEvent LoopGuard::finish_text() noexcept {
    if (end_sentence()) {
        return {LoopReason::NearDuplicate, config_.action};
    }
    return {};
}

} // namespace think_loop
