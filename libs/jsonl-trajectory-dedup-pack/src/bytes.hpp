#pragma once

#include "traj/parser.hpp"

#include <bit>
#include <cstring>
#include <stdexcept>

namespace traj::detail {
template<class T>
T load(const char* p) {
    T value{};
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&value, p, sizeof(T));
    } else {
        for (std::size_t i = 0; i < sizeof(T); ++i)
            value |= T(static_cast<unsigned char>(p[i])) << (8 * i);
    }
    return value;
}

template<class T>
void store(char* p, T value) {
    for (std::size_t i = 0; i < sizeof(T); ++i)
        p[i] = static_cast<char>(value >> (8 * i));
}

inline TurnView next_turn(std::string_view& bytes) {
    if (bytes.size() < 5 || static_cast<unsigned char>(bytes[0]) > 3)
        throw std::runtime_error("invalid turn header");
    auto role = static_cast<Role>(bytes[0]);
    auto n = load<std::uint32_t>(bytes.data() + 1);
    bytes.remove_prefix(5);
    if (n > bytes.size()) throw std::runtime_error("invalid turn length");
    auto text = bytes.substr(0, n);
    bytes.remove_prefix(n);
    return {role, text};
}
} // namespace traj::detail
