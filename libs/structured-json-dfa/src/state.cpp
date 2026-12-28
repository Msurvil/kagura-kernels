// SPDX-License-Identifier: MIT
#include "unicode.hpp"

#include <algorithm>

namespace structured_json_dfa {
namespace detail {
namespace {
using enum Phase;

bool number_end(Phase phase, unsigned types) noexcept {
    if (phase == zero || phase == digits) return (types & integer) != 0;
    return phase == fraction || phase == exp_digits;
}

bool number_byte(Phase& phase, unsigned types, std::uint8_t b) noexcept {
    if (b >= '0' && b <= '9') {
        switch (phase) {
        case sign: phase = b == '0' ? zero : digits; return true;
        case digits: case fraction: case exp_digits: return true;
        case dot: phase = fraction; return true;
        case exponent: case exp_sign: phase = exp_digits; return true;
        default: return false;
        }
    }
    if (!(types & real)) return false;
    if (b == '.' && (phase == zero || phase == digits)) {
        phase = dot;
        return true;
    }
    if ((b == 'e' || b == 'E') && (phase == zero || phase == digits || phase == fraction)) {
        phase = exponent;
        return true;
    }
    if ((b == '+' || b == '-') && phase == exponent) {
        phase = exp_sign;
        return true;
    }
    return false;
}
} // namespace

void Machine::finish(ConstraintState& s) noexcept {
    const auto& value_node = s.program_->nodes[s.node_];
    if (value_node.parent == none) {
        s.phase_ = done;
    } else {
        s.node_ = value_node.parent;
        s.phase_ = value_node.in_array ? array_after : object_after;
        if (value_node.in_array) ++s.frames_[s.depth_ - 1];
    }
}

bool Machine::complete(const ConstraintState& s) noexcept {
    if (s.phase_ == done) return true;
    const auto& node = s.program_->nodes[s.node_];
    return node.parent == none && number_end(s.phase_, node.types);
}

bool Machine::text_byte(ConstraintState& s, std::uint8_t b) noexcept {
    const auto& node = s.program_->nodes[s.node_];
    const bool is_key = s.phase_ == key;
    if (!is_key && s.length_ == node.max_length && b != '"') return false;

    const auto result = decode(s.decoder_, b);
    if (result == Result::error) return false;
    const auto& matches = s.program_->matches;
    if (result == Result::close) {
        if (is_key) {
            const Id index = matches[s.match_].terminal;
            if (index == none) return false;
            const auto bit = std::uint64_t{1} << index;
            auto& seen = s.frames_[s.depth_ - 1];
            if (seen & bit) return false;
            seen |= bit;
            s.node_ = node.properties[index];
            s.phase_ = colon;
        } else {
            if (s.length_ < node.min_length ||
                (s.match_ != none && matches[s.match_].terminal == none)) return false;
            finish(s);
        }
        return true;
    }
    if (s.match_ != none) {
        const auto& edges = matches[s.match_].edges;
        const auto available = is_key ? ~s.frames_[s.depth_ - 1] : unlimited;
        if (result == Result::more) {
            return std::any_of(edges.begin(), edges.end(), [&](const Match::Edge& edge) {
                return (matches[edge.child].candidates & available) &&
                       can_match(s.decoder_, edge.scalar);
            });
        }
        const auto scalar = s.decoder_.partial;
        const auto it = std::lower_bound(edges.begin(), edges.end(), scalar,
            [](const Match::Edge& edge, char32_t c) { return edge.scalar < c; });
        if (it == edges.end() || it->scalar != scalar ||
            !(matches[it->child].candidates & available)) return false;
        s.match_ = it->child;
    }
    if (result == Result::scalar) ++s.length_;
    return true;
}

bool Machine::step(ConstraintState& s, std::uint8_t b) noexcept {
    using enum Phase;
    // Only the numeric delimiter and the first byte of an array item need
    // reprocessing. Each pass consumes a byte or resolves one such boundary.
    for (;;) {
        const auto& node = s.program_->nodes[s.node_];
        if (s.phase_ == key || s.phase_ == text) return text_byte(s, b);
        if (s.phase_ >= sign) {
            if (number_byte(s.phase_, node.types, b)) return true;
            if (!number_end(s.phase_, node.types)) return false;
            finish(s);
            continue;
        }
        if (s.phase_ >= true_word) {
            const std::string_view word = s.phase_ == true_word ? "true" :
                                          s.phase_ == false_word ? "false" : "null";
            if (b != static_cast<std::uint8_t>(word[s.literal_pos_])) return false;
            if (++s.literal_pos_ == word.size()) finish(s);
            return true;
        }
        if (whitespace(b)) return true;
        switch (s.phase_) {
        case value:
            if (b == '{' && (node.types & object)) {
                s.frames_[s.depth_++] = 0;
                s.phase_ = object_first;
            } else if (b == '[' && (node.types & array)) {
                s.frames_[s.depth_++] = 0;
                s.phase_ = array_first;
            } else if (b == '"' && (node.types & string)) {
                s.phase_ = text;
                s.match_ = node.strings;
                s.decoder_ = {};
                s.length_ = 0;
            } else if (((b == 't' || b == 'f') && (node.types & boolean)) ||
                       (b == 'n' && (node.types & null))) {
                s.phase_ = b == 't' ? true_word : b == 'f' ? false_word : null_word;
                s.literal_pos_ = 1;
            } else if ((node.types & (integer | real)) &&
                       (b == '-' || (b >= '0' && b <= '9'))) {
                s.phase_ = b == '-' ? sign : b == '0' ? zero : digits;
            } else {
                return false;
            }
            return true;
        case done: return false;
        case colon:
            if (b != ':') return false;
            s.phase_ = value;
            return true;
        case object_first: case object_key: case object_after: {
            const auto seen = s.frames_[s.depth_ - 1];
            if (b == '}' && s.phase_ != object_key && (seen & node.required) == node.required) {
                --s.depth_;
                finish(s);
                return true;
            }
            if (!(s.program_->matches[node.keys].candidates & ~seen)) return false;
            if (s.phase_ == object_after) {
                if (b != ',') return false;
                s.phase_ = object_key;
            } else {
                if (b != '"') return false;
                s.phase_ = key;
                s.match_ = node.keys;
                s.decoder_ = {};
                s.length_ = 0;
            }
            return true;
        }
        case array_first: case array_after: {
            const auto count = s.frames_[s.depth_ - 1];
            if (b == ']' && count >= node.min_items) {
                --s.depth_;
                finish(s);
                return true;
            }
            if (count >= node.max_items) return false;
            const bool first = s.phase_ == array_first;
            if (!first && b != ',') return false;
            s.node_ = node.items;
            s.phase_ = value;
            if (first) continue;
            return true;
        }
        default: return false;
        }
    }
}

} // namespace detail

std::optional<ConstraintState> advance_byte(const ConstraintState& state, std::uint8_t byte) noexcept {
    auto next = state;
    if (!detail::Machine::step(next, byte)) return std::nullopt;
    return next;
}

static bool feed(ConstraintState& next, std::string_view bytes) noexcept {
    for (char c : bytes) {
        if (!detail::Machine::step(next, static_cast<std::uint8_t>(c))) return false;
    }
    return true;
}

bool allows_token(const ConstraintState& state, std::string_view bytes) noexcept {
    auto next = state;
    return feed(next, bytes);
}

bool consume(ConstraintState& state, std::string_view bytes) noexcept {
    auto next = state;
    if (!feed(next, bytes)) return false;
    state = next;
    return true;
}

bool is_complete(const ConstraintState& state) noexcept {
    return detail::Machine::complete(state);
}
} // namespace structured_json_dfa
