// SPDX-License-Identifier: MIT
#pragma once

#include "structured_json_dfa.hpp"

#include <limits>
#include <vector>

namespace structured_json_dfa::detail {

using Id = std::uint32_t;
inline constexpr Id none = std::numeric_limits<Id>::max();
inline constexpr auto unlimited = std::numeric_limits<std::uint64_t>::max();

enum Type : unsigned {
    object = 1, array = 2, string = 4, integer = 8, real = 16, boolean = 32, null = 64
};

// A decoded scalar trie. For keys, candidates excludes entire subtrees as
// soon as all properties below them have already been used.
struct Match {
    struct Edge {
        char32_t scalar;
        Id child;
    };
    std::vector<Edge> edges;
    std::uint64_t candidates = 0;
    Id terminal = none;
};

// Each alternative in a simple union uses its own leading byte class.
// The schema is a tree, so the return address is static for every child.
struct Node {
    Id parent = none;
    bool in_array = false;
    unsigned types = 0;
    std::vector<Id> properties;
    std::uint64_t required = 0;
    Id keys = none;
    Id items = none;
    std::uint64_t min_items = 0, max_items = unlimited;
    Id strings = none;
    std::uint64_t min_length = 0, max_length = unlimited;
};

struct Program {
    std::vector<Node> nodes;
    std::vector<Match> matches;
};

// Keep literals and numbers as the final two groups for Machine::step.
enum class Phase : std::uint8_t {
    value, done,
    object_first, object_key, key, colon, object_after,
    array_first, array_after,
    text, true_word, false_word, null_word,
    sign, zero, digits, dot, fraction, exponent, exp_sign, exp_digits
};

struct Machine {
    static bool step(ConstraintState& s, std::uint8_t b) noexcept;
    static bool complete(const ConstraintState& s) noexcept;
    static void finish(ConstraintState& s) noexcept;
    static bool text_byte(ConstraintState& s, std::uint8_t b) noexcept;
};

inline bool whitespace(std::uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

} // namespace structured_json_dfa::detail
