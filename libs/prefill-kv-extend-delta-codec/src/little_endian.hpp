#pragma once

#include "kvextend/hash.hpp"

#include <bit>
#include <concepts>

namespace kvextend::detail {

template<std::unsigned_integral T>
constexpr auto little_endian(T value) noexcept {
    std::array<Byte, sizeof(T)> bytes{};
    if constexpr (std::endian::native == std::endian::little) {
        return std::bit_cast<decltype(bytes)>(value);
    }
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<Byte>(value >> (8 * i));
    }
    return bytes;
}

} // namespace kvextend::detail
