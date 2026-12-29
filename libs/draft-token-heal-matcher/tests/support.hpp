#pragma once

#include "token_heal/reconciler.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <source_location>

namespace test {

using Ids = std::vector<token_heal::TokenId>;
using Mask = std::vector<token_heal::MaskWord>;

inline void check(bool condition, std::source_location loc = std::source_location::current()) {
    if (!condition) {
        std::cerr << loc.file_name() << '(' << loc.line() << ") check failed\n";
        std::exit(1);
    }
}

template<class Exception, class Operation>
void expect_throw(Operation run, std::source_location loc = std::source_location::current()) {
    try {
        run();
    } catch (const Exception&) {
        return;
    }
    test::check(false, loc);
}

inline bool same(token_heal::Tokens actual, const Ids& expected) {
    return std::equal(actual.begin(), actual.end(), expected.begin(), expected.end());
}

inline std::string decode(const token_heal::Vocabulary& vocab, token_heal::Tokens input) {
    std::string bytes;
    for (auto id : input) {
        bytes.append(vocab.piece(id));
    }
    return bytes;
}

} // namespace test
