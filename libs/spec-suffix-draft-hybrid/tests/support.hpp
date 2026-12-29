#pragma once

#include "spec_suffix/suffix_automaton.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(expression) do { \
    if (!(expression)) { \
        std::fprintf(stderr, "%s(%d) check failed for %s\n", __FILE__, __LINE__, #expression); \
        std::abort(); \
    } \
} while (false)

namespace checks {

using namespace spec_suffix;

template<class Exception, class Operation>
void expect_throw(Operation op) {
    try {
        op();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

inline void feed(SuffixAutomaton& sam, std::initializer_list<Token> tokens) {
    for (Token token : tokens) {
        sam.extend(token);
    }
}

inline bool same(std::span<const Token> tokens, std::initializer_list<Token> expected) {
    return std::ranges::equal(tokens, expected);
}

// For every possible follower, walk backwards while tokens agree. Keeping
// the first maximum breaks ties independently of the SAM's state numbering.
inline SuffixMatch naive(std::span<const Token> history, std::span<const Token> query,
                         std::size_t budget) {
    SuffixMatch best{};
    for (std::size_t end = 1; end < history.size(); ++end) {
        std::size_t length = 0;
        while (length < end && length < query.size() &&
               history[end - length - 1] == query[query.size() - length - 1]) {
            ++length;
        }
        if (length > best.match_len) {
            best = {length, 1, history.subspan(end, (std::min)(budget, history.size() - end))};
        } else if (length && length == best.match_len) {
            ++best.frequency;
        }
    }
    return best;
}

inline void compare(const SuffixAutomaton& sam, std::span<const Token> query, std::size_t budget) {
    const auto expected = naive(sam.history(), query, budget);
    const auto result = sam.query(query, budget);
    CHECK(result.match_len == expected.match_len);
    CHECK(result.frequency == expected.frequency);
    CHECK(std::ranges::equal(result.tokens, expected.tokens));
}

} // namespace checks
