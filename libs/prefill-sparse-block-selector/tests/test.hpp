#pragma once

#include "prefill/selector.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>

namespace test {

inline void check(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d failed check: %s\n", file, line, expr);
        std::abort();
    }
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

template<class Exception, class F>
bool throws(F&& operation) {
    try {
        operation();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

inline bool matches(std::span<const std::size_t> found,
                    std::initializer_list<std::size_t> expected) {
    return std::ranges::equal(found, expected);
}

inline std::span<const prefill::Backend> backends() {
    static constexpr std::array choices{prefill::Backend::scalar, prefill::Backend::avx2};
    return std::span(choices).first(prefill::avx2_available() ? 2 : 1);
}

struct Random {
    std::uint32_t state = 72397;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float value() {
        return (static_cast<int>(next() % 513) - 256) / 128.0f;
    }
};

} // namespace test
