#pragma once

#include "l2prefetch/stream.hpp"

#include <cstdio>
#include <cstdlib>

namespace tests {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

template<class Function>
bool invalid_argument(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

template<class Function>
void every_setting(Function function) {
    for (auto hint : {l2prefetch::Hint::none, l2prefetch::Hint::t0,
                      l2prefetch::Hint::t1, l2prefetch::Hint::nta}) {
        for (auto distance : l2prefetch::distances) {
            function(l2prefetch::Setting{hint, distance});
        }
    }
}

inline void fill(std::span<std::byte> bytes) {
    std::uint32_t state = 0x714DE123u;
    for (auto& byte : bytes) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<std::byte>(state >> 24);
    }
}

inline std::uint64_t reference(std::span<const std::byte> bytes) {
    std::uint64_t sum = 0;
    for (auto byte : bytes) {
        sum += std::to_integer<unsigned>(byte);
    }
    return sum;
}

} // namespace tests

#define CHECK(...) do { if (!(__VA_ARGS__)) ::tests::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
