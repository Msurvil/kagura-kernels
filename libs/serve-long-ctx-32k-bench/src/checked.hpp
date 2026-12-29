#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace longctx::detail {

inline std::size_t product(std::size_t n, std::size_t width) {
    if (width && n > std::numeric_limits<std::size_t>::max() / width) {
        throw std::length_error("size overflow");
    }
    return n * width;
}

inline std::size_t positive(std::size_t value) {
    if (!value) throw std::invalid_argument("zero dimension or slab size");
    return value;
}

} // namespace longctx::detail
