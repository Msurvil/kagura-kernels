// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace zhl {

using Bytes = std::vector<std::uint8_t>;
using ByteView = std::span<const std::uint8_t>;
inline constexpr std::size_t max_block_size = 64u * 1024u * 1024u;

// Both codecs encode one self-contained block. Invalid settings throw
// std::invalid_argument and oversized inputs throw std::length_error.
// Decoding takes its settings from the frame and returns nullopt on invalid
// data or if the declared size exceeds either output limit.
class HuffmanCodec {
public:
    explicit HuffmanCodec(unsigned max_bits = 12); // 1..12

    [[nodiscard]] Bytes encode(ByteView input) const;
    [[nodiscard]] static std::optional<Bytes> decode(
        ByteView frame, std::size_t output_limit = max_block_size);

private:
    unsigned max_bits_;
};

class TansCodec {
public:
    explicit TansCodec(unsigned table_log = 11); // 1..12

    [[nodiscard]] Bytes encode(ByteView input) const;
    [[nodiscard]] static std::optional<Bytes> decode(
        ByteView frame, std::size_t output_limit = max_block_size);

private:
    unsigned table_log_;
};

} // namespace zhl
