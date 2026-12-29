#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mxfp4::detail {

inline std::uint64_t add(std::uint64_t x, std::uint64_t y) {
    if (y > std::numeric_limits<std::uint64_t>::max() - x)
        throw std::overflow_error("byte offset overflow");
    return x + y;
}

inline std::uint64_t multiply(std::uint64_t x, std::uint64_t y) {
    if (x && y > std::numeric_limits<std::uint64_t>::max() / x)
        throw std::overflow_error("shape or byte size overflow");
    return x * y;
}

} // namespace mxfp4::detail
