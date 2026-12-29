#pragma once

#include "kvextend/codec.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <stdexcept>
#include <string_view>

namespace test {

inline void check(bool success, const char* expression,
                  std::source_location site = std::source_location::current()) {
    if (!success) {
        std::fprintf(stderr, "%s(%u) failed: %s\n", site.file_name(),
                     static_cast<unsigned>(site.line()), expression);
        std::abort();
    }
}

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__)

template<class Function>
void rejects(Function fn, std::source_location site = std::source_location::current()) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    test::check(false, "expected invalid_argument", site);
}

inline std::vector<kvextend::Byte> hex(std::string_view text) {
    constexpr std::string_view alphabet = "0123456789abcdef";
    CHECK(text.size() % 2 == 0);
    std::vector<kvextend::Byte> result;
    for (std::size_t i = 0; i < text.size(); i += 2) {
        const auto high = alphabet.find(text[i]);
        const auto low = alphabet.find(text[i + 1]);
        CHECK(high < 16 && low < 16);
        result.push_back(static_cast<kvextend::Byte>(16 * high + low));
    }
    return result;
}

inline void same_prefix(const kvextend::Prefix& a, const kvextend::Prefix& b) {
    CHECK(a.layout() == b.layout());
    CHECK(std::ranges::equal(a.tokens(), b.tokens()));
    CHECK(std::ranges::equal(a.block_hashes(), b.block_hashes()));
    CHECK(std::ranges::equal(a.checkpoints(), b.checkpoints()));
    CHECK(a.digest() == b.digest());
}

} // namespace test
