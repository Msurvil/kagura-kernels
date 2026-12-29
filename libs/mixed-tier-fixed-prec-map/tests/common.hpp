#pragma once

#include <fpm/fixed_precision_map.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s:%d: failed: %s\n", file, line, expression);
    std::abort();
}

#define REQUIRE(...) do { if (!(__VA_ARGS__)) test::fail(__FILE__, __LINE__, #__VA_ARGS__); } while (false)

template<class Error, class Action>
void throws(Action action, const char* file, int line, const char* expression) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    fail(file, line, expression);
}

#define REQUIRE_THROWS(error, ...) \
    test::throws<error>([&] { (void)(__VA_ARGS__); }, __FILE__, __LINE__, #__VA_ARGS__)

inline fpm::Tier reference(std::uint32_t layer, std::uint32_t id, std::uint32_t tiers) {
    return static_cast<fpm::Tier>((layer * 7 + id * 5 + layer * id * 3 + (id >> 2)) % tiers);
}

inline fpm::FixedPrecisionMap make_map(std::uint32_t layers, std::uint32_t experts,
                                       std::uint32_t tiers, bool reverse = false) {
    std::vector<std::uint64_t> costs(tiers);
    for (std::uint32_t t = 0; t < tiers; ++t) {
        costs[t] = (std::uint64_t{t} + 1) << 32;
    }
    fpm::Builder builder(layers, experts, costs);
    for (std::uint32_t i = 0; i < layers * experts; ++i) {
        const auto index = reverse ? layers * experts - 1 - i : i;
        const auto layer = index / experts;
        const auto id = index % experts;
        builder.set(layer, id, reference(layer, id, tiers));
    }
    return builder.build();
}

inline fpm::Builder example() {
    constexpr std::array<std::uint64_t, 3> costs{0, 3, 500};
    fpm::Builder builder(2, 3, costs);
    builder.set(0, 1, 1).set(0, 2, 2).set(1, 0, 1).set(1, 2, 2);
    return builder;
}

} // namespace test
