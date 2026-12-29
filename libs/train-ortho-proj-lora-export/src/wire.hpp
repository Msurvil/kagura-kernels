#pragma once

#include "precision.hpp"

namespace ortho_lora::wire {
using detail::add;
using detail::multiply;
using detail::require;
using namespace std::literals::string_view_literals;

constexpr std::uint32_t magic = 0x46554747;
constexpr std::uint32_t version = 3;
constexpr std::uint32_t uint_type = 4, float_type = 6, string_type = 8, array_type = 9;
constexpr auto suffix_a = ".lora_a"sv;
constexpr auto suffix_b = ".lora_b"sv;

inline void check_alignment(std::uint32_t alignment) {
    require(alignment && alignment % 8 == 0, "GGUF alignment must be a positive multiple of eight");
}

inline std::size_t aligned(std::size_t size, std::uint32_t alignment) {
    const auto extra = size % alignment;
    return extra == 0 ? size : add(size, alignment - extra);
}

inline std::size_t width(Precision type) {
    switch (type) {
        case Precision::fp32: return 4;
        case Precision::fp16:
        case Precision::bf16: return 2;
    }
    throw std::invalid_argument("unsupported GGUF tensor precision");
}

inline void check_text(std::string_view text) {
    require(!text.empty() && text.find('\0') == std::string_view::npos, "invalid GGUF identifier");
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i++]);
        if (first < 128) continue;
        require(first >= 0xc2 && first <= 0xf4, "invalid UTF-8 leading byte");
        const unsigned count = first < 0xe0 ? 1u : first < 0xf0 ? 2u : 3u;
        require(count <= text.size() - i, "truncated UTF-8 identifier");
        // Restrict the second byte to exclude overlong sequences, surrogates
        // and code points above U+10FFFF.
        const auto second = static_cast<unsigned char>(text[i]);
        require((first != 0xe0 || second >= 0xa0) && (first != 0xed || second < 0xa0) &&
                (first != 0xf0 || second >= 0x90) && (first != 0xf4 || second < 0x90),
                "invalid UTF-8 code point");
        for (unsigned j = 0; j < count; ++j)
            require((static_cast<unsigned char>(text[i++]) & 0xc0u) == 0x80u,
                    "invalid UTF-8 continuation byte");
    }
}

inline void check_name(std::string_view name) {
    check_text(name);
    require(name.size() <= 64 && name.size() > suffix_a.size(), "invalid GGUF tensor name length");
}
} // namespace ortho_lora::wire
