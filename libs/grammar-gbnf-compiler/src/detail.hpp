// SPDX-License-Identifier: MIT
#pragma once

#include <gbnf/gbnf.hpp>

#include <bitset>
#include <limits>
#include <vector>

namespace gbnf::detail {

using Index = std::uint32_t;
using ByteSet = std::bitset<256>;

inline Index checked_index(std::size_t value) {
    if (value >= std::numeric_limits<Index>::max()) {
        throw std::length_error("GBNF index capacity exceeded");
    }
    return static_cast<Index>(value);
}

enum class Op { ret, match, call, split };

struct Instruction {
    Op op;
    Index arg;  // byte set, rule index, or first split target
    Index next; // continuation or second split target
};

struct Program {
    std::vector<Instruction> code{{Op::ret, 0, 0}};
    std::vector<ByteSet> sets;
    std::vector<Index> entries;
    Index root = 0;
    std::size_t max_depth = 0;
};

// Only stacks paused at a match instruction survive a step. Store all their
// return addresses in one flat buffer, outermost return first.
struct Active {
    Index pc;
    Index offset;
    Index depth;
    bool operator==(const Active&) const = default;
};

struct Frontier {
    std::vector<Active> active;
    std::vector<Index> returns;
    ByteSet allowed;
    bool accepting = false;
    bool operator==(const Frontier&) const = default;
};

// Expand epsilon transitions iteratively until every branch needs a byte
// or reaches the end of the root rule.
void start(const Program& program, Frontier& out);
bool step(const Program& program, const Frontier& from, std::uint8_t byte, Frontier& out);

} // namespace gbnf::detail
