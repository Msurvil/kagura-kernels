#pragma once

#include "draft_tap_ring/tap_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tap_tests {

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

inline std::vector<draft_tap::quantized_word> frame(std::size_t width, std::uint16_t seed) {
    std::vector<draft_tap::quantized_word> result(width);
    for (std::size_t i = 0; i < width; ++i) {
        result[i] = static_cast<std::uint16_t>(seed + i * 17U);
    }
    return result;
}

inline void require_equal(std::span<const draft_tap::quantized_word> actual,
                          std::span<const draft_tap::quantized_word> expected,
                          const char* message) {
    require(actual.size() == expected.size(), message);
    require(std::equal(actual.begin(), actual.end(), expected.begin()), message);
}

inline int run(void (*test)()) {
    try {
        test();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

} // namespace tap_tests
