#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace wal::detail {

// Reflected Castagnoli polynomial. Each successive slice accounts for
// one more zero byte following the indexed byte.
inline constexpr auto crc_tables = [] {
    std::array<std::array<std::uint32_t, 256>, 8> tables{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        auto x = i;
        for (int bit = 0; bit < 8; ++bit) {
            x = (x >> 1) ^ ((x & 1u) ? 0x82f63b78u : 0u);
        }
        tables[0][i] = x;
    }
    for (std::size_t slice = 1; slice < tables.size(); ++slice) {
        for (std::size_t i = 0; i < 256; ++i) {
            const auto x = tables[slice - 1][i];
            tables[slice][i] = (x >> 8) ^ tables[0][x & 255];
        }
    }
    return tables;
}();

inline std::uint32_t crc32c(std::string_view bytes, std::uint32_t prior = 0) noexcept {
    const auto& t = crc_tables;
    auto crc = ~prior;
    if constexpr (std::endian::native == std::endian::little) {
        while (bytes.size() >= 8) {
            std::uint32_t a, b;
            std::memcpy(&a, bytes.data(), 4);
            std::memcpy(&b, bytes.data() + 4, 4);
            a ^= crc;
            crc = t[7][a & 255] ^ t[6][(a >> 8) & 255] ^ t[5][(a >> 16) & 255] ^
                  t[4][a >> 24] ^ t[3][b & 255] ^ t[2][(b >> 8) & 255] ^
                  t[1][(b >> 16) & 255] ^ t[0][b >> 24];
            bytes.remove_prefix(8);
        }
    }
    for (char byte : bytes) {
        crc = (crc >> 8) ^ t[0][(crc ^ static_cast<unsigned char>(byte)) & 255];
    }
    return ~crc;
}

}  // namespace wal::detail
