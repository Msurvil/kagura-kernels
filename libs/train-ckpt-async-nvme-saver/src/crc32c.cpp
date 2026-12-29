#include <ckpt/checkpoint.hpp>

#include <array>
#include <cstring>

#if !defined(CKPT_PORTABLE_CRC)
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC)
#include <intrin.h>
#define CKPT_CRC_X64
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#define CKPT_CRC_X64
#endif
#endif

namespace ckpt {
namespace {

constexpr auto make_tables() {
    std::array<std::array<std::uint32_t, 256>, 8> tables{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        auto crc = i;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
        tables[0][i] = crc;
    }
    for (std::size_t n = 1; n < tables.size(); ++n) {
        for (std::size_t i = 0; i < 256; ++i) {
            const auto previous = tables[n - 1][i];
            tables[n][i] = (previous >> 8) ^ tables[0][previous & 255];
        }
    }
    return tables;
}

constexpr auto tables = make_tables();

std::uint32_t portable(std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = 0xffffffffu;
    while (bytes.size() >= 8) {
        for (unsigned i = 0; i < 4; ++i)
            crc ^= std::to_integer<std::uint32_t>(bytes[i]) << (i * 8);
        crc = tables[7][crc & 255] ^ tables[6][(crc >> 8) & 255] ^
              tables[5][(crc >> 16) & 255] ^ tables[4][crc >> 24] ^
              tables[3][std::to_integer<unsigned>(bytes[4])] ^
              tables[2][std::to_integer<unsigned>(bytes[5])] ^
              tables[1][std::to_integer<unsigned>(bytes[6])] ^
              tables[0][std::to_integer<unsigned>(bytes[7])];
        bytes = bytes.subspan(8);
    }
    for (auto b : bytes)
        crc = tables[0][(crc ^ std::to_integer<unsigned>(b)) & 255] ^ (crc >> 8);
    return ~crc;
}

#ifdef CKPT_CRC_X64
bool accelerated() noexcept {
#ifdef _MSC_VER
    int registers[4]{};
    __cpuid(registers, 1);
    return (registers[2] & (1 << 20)) != 0;
#else
    return __builtin_cpu_supports("sse4.2");
#endif
}

#ifndef _MSC_VER
__attribute__((target("sse4.2")))
#endif
std::uint32_t hardware(std::span<const std::byte> bytes) noexcept {
    std::uint64_t crc = 0xffffffffu;
    while (bytes.size() >= 8) {
        std::uint64_t word;
        std::memcpy(&word, bytes.data(), sizeof(word));
        crc = _mm_crc32_u64(crc, word);
        bytes = bytes.subspan(8);
    }
    auto tail = static_cast<std::uint32_t>(crc);
    for (auto b : bytes)
        tail = _mm_crc32_u8(tail, std::to_integer<unsigned char>(b));
    return ~tail;
}
#endif

} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
#ifdef CKPT_CRC_X64
    static const bool use_hardware = accelerated();
    if (use_hardware) return hardware(bytes);
#endif
    return portable(bytes);
}

} // namespace ckpt
