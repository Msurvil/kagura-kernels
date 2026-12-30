#pragma once

#include <serve_json/token_mask.hpp>

#include <cstdlib>
#include <iostream>
#include <source_location>
#include <string_view>

namespace test {

inline void check(bool predicate, std::source_location where = std::source_location::current()) {
    if (!predicate) {
        std::cerr << where.file_name() << '(' << where.line() << ") check failed\n";
        std::abort();
    }
}

inline void document(const serve_json::Dfa& dfa, std::string_view value, bool valid,
                     std::source_location where = std::source_location::current()) {
    if (dfa.accepts(value) != valid) {
        std::cerr << "Unexpected document verdict for [" << value << "]\n";
        test::check(false, where);
    }
    auto state = dfa.start();
    bool live = true;
    for (unsigned char c : value) {
        if (!dfa.advance_byte(state, c)) {
            live = false;
            break;
        }
    }
    test::check((live && dfa.accepting(state)) == valid, where);
}

inline serve_json::State prefix(const serve_json::Dfa& dfa, std::string_view value,
                                std::source_location where = std::source_location::current()) {
    auto state = dfa.start();
    test::check(dfa.advance(state, value), where);
    return state;
}

template<class Exception, class Action>
void throws(Action action, std::source_location where = std::source_location::current()) {
    try { action(); }
    catch (const Exception&) { return; }
    test::check(false, where);
}

inline bool bit(const std::vector<std::uint64_t>& bits, std::size_t i) {
    return ((bits[i / 64] >> (i % 64)) & 1) != 0;
}

} // namespace test
