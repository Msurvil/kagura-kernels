#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kvwal::detail {

template<class T>
inline T load(const std::byte* p) noexcept {
    T result{};
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&result, p, sizeof(T));
    } else {
        for (unsigned i = 0; i < sizeof(T); ++i)
            result |= T(p[i]) << (8 * i);
    }
    return result;
}

template<class T>
inline void put(std::byte* p, T value) noexcept {
    for (unsigned i = 0; i < sizeof(T); ++i)
        p[i] = static_cast<std::byte>((value >> (8 * i)) & 255U);
}

inline constexpr std::uint64_t bias = 0x47b6953f42d97c15ULL;

#ifdef KVWAL_HAVE_AVX2
void vector_rounds(std::uint64_t* lanes, const std::byte* data, std::size_t count) noexcept;
#endif

} // namespace kvwal::detail
