#pragma once

#include "tk64/archive.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <type_traits>

namespace tk64::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

using Byte = std::byte;
using Bytes = std::span<const Byte>;

template<class T>
T load(const Byte* p) noexcept {
    static_assert(std::is_unsigned_v<T>);
    T x{};
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&x, p, sizeof(T));
    } else {
        for (std::size_t i = 0; i < sizeof(T); ++i)
            x |= static_cast<T>(std::to_integer<T>(p[i]) << (8 * i));
    }
    return x;
}

template<class T>
void store(Byte* p, T value) noexcept {
    static_assert(std::is_unsigned_v<T>);
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(p, &value, sizeof(T));
    } else {
        for (std::size_t i = 0; i < sizeof(T); ++i)
            p[i] = static_cast<Byte>((value >> (8 * i)) & 255u);
    }
}

class Crc32c {
public:
    void update(Bytes bytes) noexcept;
    [[nodiscard]] std::uint32_t value() const noexcept { return ~state_; }
private:
    std::uint32_t state_{UINT32_MAX};
};

inline std::uint32_t crc32c(Bytes bytes) noexcept {
    Crc32c crc;
    crc.update(bytes);
    return crc.value();
}

inline constexpr std::size_t prefix_size = 25;
inline constexpr std::size_t min_record = prefix_size + k / 8 + k - 1;
inline constexpr std::size_t max_record = prefix_size + k * 4 + (k - 1) * 7;

std::size_t encode(const Top64& sample, std::span<Byte, max_record> buffer);

} // namespace tk64::detail
