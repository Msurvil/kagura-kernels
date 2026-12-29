#include "kvcal/serialization.hpp"
#include "detail.hpp"

namespace kvcal {
namespace {

constexpr std::size_t header = 24, checksum = 4;

void append(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned i = 0; i < 32; i += 8)
        bytes.push_back(static_cast<std::uint8_t>(value >> i));
}

std::uint32_t read32(std::span<const std::uint8_t> bytes, std::size_t pos) {
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i)
        value |= static_cast<std::uint32_t>(bytes[pos + i]) << (8 * i);
    return value;
}

std::size_t encoded_size(Spec s) {
    const std::size_t width = detail::asymmetric(s.format) ? 5 : 4;
    const auto count = s.scales_per_token();
    if (count > (std::numeric_limits<std::size_t>::max() - header - checksum) / width)
        throw std::overflow_error("scale table too large");
    return header + width * count + checksum;
}

} // namespace

std::uint32_t crc32c(std::span<const std::uint8_t> bytes) noexcept {
    std::uint32_t crc = 0xffffffffu;
    for (const auto byte : bytes) {
        crc ^= byte;
        for (int i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
    }
    return ~crc;
}

std::vector<std::uint8_t> serialize(const ScaleTable& table) {
    const auto s = table.spec;
    detail::require(table.scales.size() == s.scales_per_token(), "wrong scale table size");
    detail::check_scales(s.format, table.scales);
    std::vector<std::uint8_t> bytes;
    bytes.reserve(encoded_size(s));
    append(bytes, 0x3153564bu); // KVS1
    append(bytes, static_cast<std::uint32_t>(s.format));
    append(bytes, s.layer);
    append(bytes, s.heads);
    append(bytes, s.channels);
    append(bytes, s.group_size);
    for (const auto scale : table.scales) {
        append(bytes, std::bit_cast<std::uint32_t>(scale.step));
        if (detail::asymmetric(s.format))
            bytes.push_back(static_cast<std::uint8_t>(scale.zero_point));
    }
    append(bytes, crc32c(bytes));
    return bytes;
}

ScaleTable deserialize(std::span<const std::uint8_t> bytes) {
    detail::require(bytes.size() >= header + checksum, "truncated KVS1 header");
    detail::require(read32(bytes, 0) == 0x3153564bu, "invalid KVS1 magic");
    const auto format = read32(bytes, 4);
    detail::require(format <= 255, "invalid KVS1 flags");
    const Spec s{read32(bytes, 8), read32(bytes, 12), read32(bytes, 16), read32(bytes, 20),
                 static_cast<Format>(format)};
    detail::require(bytes.size() == encoded_size(s), "invalid KVS1 length");
    const auto end = bytes.size() - checksum;
    detail::require(crc32c(bytes.first(end)) == read32(bytes, end), "invalid KVS1 checksum");

    ScaleTable result{s, std::vector<Scale>(s.scales_per_token())};
    std::size_t cursor = header;
    for (auto& scale : result.scales) {
        scale.step = std::bit_cast<float>(read32(bytes, cursor));
        cursor += 4;
        scale.zero_point = detail::asymmetric(s.format) ? detail::signed_byte(bytes[cursor++])
                                                        : detail::default_zero(s.format);
    }
    detail::check_scales(s.format, result.scales);
    return result;
}

} // namespace kvcal
