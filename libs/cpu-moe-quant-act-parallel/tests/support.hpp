#pragma once

#include "moe_quant/dispatcher.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <source_location>
#include <type_traits>
#include <vector>

namespace test {

inline void check(bool condition,
                  std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "Check failed at %s:%u\n", where.file_name(),
                     static_cast<unsigned>(where.line()));
        std::abort();
    }
}

template<class E, class F>
void expect_throw(F fn, std::source_location where = std::source_location::current()) {
    try {
        fn();
    } catch (const E&) {
        return;
    }
    test::check(false, where);
}

inline void same_block(const moe_quant::Block32& actual, const moe_quant::Block32& expected,
                       std::source_location where = std::source_location::current()) {
    // Block32 has no padding. Include both signs of zero in the scale comparison.
    test::check(std::memcmp(&actual, &expected, sizeof(actual)) == 0, where);
}

template<class T>
T encode(float value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return moe_quant::BFloat16::from_float(value);
    }
}

inline std::uint32_t next_bits(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

template<class T>
std::vector<T> input(std::size_t count, std::uint32_t seed = 1319) {
    std::vector<T> values(count);
    for (auto& x : values) {
        const auto bits = test::next_bits(seed);
        x = test::encode<T>((static_cast<int>(bits % 200001) - 100000) / 8192.0f);
    }
    return values;
}

template<class T>
void verify(const moe_quant::BatchView& batch, const std::vector<T>& values) {
    test::check(batch.tokens() * batch.hidden() == values.size());
    for (std::size_t m = 0; m < batch.tokens(); ++m) {
        for (std::size_t b = 0; b < batch.blocks_per_row(); ++b) {
            const auto column = b * moe_quant::block_size;
            const auto count = std::min(moe_quant::block_size, batch.hidden() - column);
            const auto* src = values.data() + m * batch.hidden() + column;
            const auto expected = moe_quant::quantize_block(std::span(src, count),
                                                             moe_quant::Backend::scalar);
            test::same_block(batch.block(m, b), expected);
        }
    }
}

} // namespace test
