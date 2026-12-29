// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace markov_prefetch::detail {

inline std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > (std::numeric_limits<std::size_t>::max)() / b)
        throw std::length_error("table or trace size overflow");
    return a * b;
}

} // namespace markov_prefetch::detail
