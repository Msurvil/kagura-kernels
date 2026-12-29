#pragma once

#include "gguf/format.hpp"
#include <limits>

namespace gguf::detail {

inline std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) throw Error("GGUF size overflow");
    return a + b;
}

inline std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b) throw Error("GGUF size overflow");
    return a * b;
}

inline std::size_t checked_length(std::uint64_t length, std::size_t limit) {
    if (!length || length > limit) throw Error("invalid GGUF name length");
    return static_cast<std::size_t>(length);
}

} // namespace gguf::detail
