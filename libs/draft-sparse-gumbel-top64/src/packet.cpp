#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace draft_sparse_gumbel_top64 {
namespace {

constexpr std::size_t kHeaderSize = 28U;
constexpr std::uint8_t kVersion = 1U;

void append_u16(std::vector<std::byte>& out, std::uint16_t value) {
    out.push_back(static_cast<std::byte>(value & 0xFFU));
    out.push_back(static_cast<std::byte>((value >> 8U) & 0xFFU));
}

void append_u32(std::vector<std::byte>& out, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
        out.push_back(static_cast<std::byte>((value >> shift) & 0xFFU));
    }
}

void append_u64(std::vector<std::byte>& out, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        out.push_back(static_cast<std::byte>((value >> shift) & 0xFFU));
    }
}

std::uint16_t read_u16(std::span<const std::byte> bytes, std::size_t& offset) {
    if (offset + 2U > bytes.size()) {
        throw std::runtime_error("truncated GT64 packet");
    }
    const auto a = std::to_integer<std::uint16_t>(bytes[offset]);
    const auto b = std::to_integer<std::uint16_t>(bytes[offset + 1U]);
    offset += 2U;
    return static_cast<std::uint16_t>(a | (b << 8U));
}

std::uint32_t read_u32(std::span<const std::byte> bytes, std::size_t& offset) {
    if (offset + 4U > bytes.size()) {
        throw std::runtime_error("truncated GT64 packet");
    }
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
        value |= static_cast<std::uint32_t>(std::to_integer<unsigned>(bytes[offset++])) << shift;
    }
    return value;
}

std::uint64_t read_u64(std::span<const std::byte> bytes, std::size_t& offset) {
    if (offset + 8U > bytes.size()) {
        throw std::runtime_error("truncated GT64 packet");
    }
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        value |= static_cast<std::uint64_t>(std::to_integer<unsigned>(bytes[offset++])) << shift;
    }
    return value;
}

void append_varint(std::vector<std::byte>& out, std::uint32_t value) {
    while (value >= 0x80U) {
        out.push_back(static_cast<std::byte>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<std::byte>(value));
}

std::uint32_t read_varint(std::span<const std::byte> bytes, std::size_t& offset) {
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 35U; shift += 7U) {
        if (offset >= bytes.size()) {
            throw std::runtime_error("truncated GT64 id varint");
        }
        const std::uint8_t byte = std::to_integer<std::uint8_t>(bytes[offset++]);
        if (shift == 28U && (byte & 0xF0U) != 0U) {
            throw std::runtime_error("GT64 id varint overflow");
        }
        value |= static_cast<std::uint32_t>(byte & 0x7FU) << shift;
        if ((byte & 0x80U) == 0U) {
            return value;
        }
    }
    throw std::runtime_error("GT64 id varint overflow");
}

}  // namespace

float packet_probability_sum(const ProbabilityPacket& packet) noexcept {
    float sum = packet.tail_mass;
    const std::size_t count = std::min<std::size_t>(packet.count, kMaxTopK);
    for (std::size_t i = 0; i < count; ++i) {
        sum += fp16_to_float(packet.entries[i].probability_fp16);
    }
    return sum;
}

std::uint32_t packet_crc32c(std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const std::byte byte : bytes) {
        crc ^= std::to_integer<std::uint8_t>(byte);
        for (unsigned bit = 0; bit < 8U; ++bit) {
            const std::uint32_t mask = static_cast<std::uint32_t>(-(crc & 1U));
            crc = (crc >> 1U) ^ (0x82F63B78U & mask);
        }
    }
    return ~crc;
}

std::vector<std::byte> encode_packet(const ProbabilityPacket& packet) {
    if (packet.count > kMaxTopK) {
        throw std::invalid_argument("GT64 packet count exceeds 64");
    }
    if (!std::isfinite(packet.tail_mass) || packet.tail_mass < 0.0F ||
        !std::isfinite(packet.temperature) || packet.temperature <= 0.0F) {
        throw std::invalid_argument("invalid GT64 packet metadata");
    }
    std::vector<std::byte> payload;
    payload.reserve(static_cast<std::size_t>(packet.count) * 4U);
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < packet.count; ++i) {
        const PacketEntry entry = packet.entries[i];
        if (i != 0U && entry.vocab_id <= previous) {
            throw std::invalid_argument("GT64 IDs must be strictly sorted");
        }
        const float probability = fp16_to_float(entry.probability_fp16);
        if (!std::isfinite(probability) || probability < 0.0F) {
            throw std::invalid_argument("GT64 probabilities must be finite and non-negative");
        }
        const std::uint32_t delta = i == 0U ? entry.vocab_id : entry.vocab_id - previous;
        append_varint(payload, delta);
        append_u16(payload, entry.probability_fp16);
        previous = entry.vocab_id;
    }

    std::vector<std::byte> packet_bytes;
    packet_bytes.reserve(kHeaderSize + payload.size() + 4U);
    packet_bytes.push_back(std::byte{'G'});
    packet_bytes.push_back(std::byte{'T'});
    packet_bytes.push_back(std::byte{'6'});
    packet_bytes.push_back(std::byte{'4'});
    packet_bytes.push_back(static_cast<std::byte>(kVersion));
    packet_bytes.push_back(std::byte{0});
    packet_bytes.push_back(static_cast<std::byte>(packet.count));
    packet_bytes.push_back(std::byte{0});
    append_u32(packet_bytes, static_cast<std::uint32_t>(payload.size()));
    append_u32(packet_bytes, std::bit_cast<std::uint32_t>(packet.tail_mass));
    append_u32(packet_bytes, std::bit_cast<std::uint32_t>(packet.temperature));
    append_u64(packet_bytes, packet.rng_seed);
    packet_bytes.insert(packet_bytes.end(), payload.begin(), payload.end());
    append_u32(packet_bytes, packet_crc32c(packet_bytes));
    return packet_bytes;
}

ProbabilityPacket decode_packet(std::span<const std::byte> bytes) {
    if (bytes.size() < kHeaderSize + 4U) {
        throw std::runtime_error("GT64 packet is truncated");
    }
    const std::size_t crc_offset = bytes.size() - 4U;
    const std::uint32_t expected_crc = static_cast<std::uint32_t>(std::to_integer<unsigned>(bytes[crc_offset])) |
                                       (static_cast<std::uint32_t>(std::to_integer<unsigned>(bytes[crc_offset + 1U])) << 8U) |
                                       (static_cast<std::uint32_t>(std::to_integer<unsigned>(bytes[crc_offset + 2U])) << 16U) |
                                       (static_cast<std::uint32_t>(std::to_integer<unsigned>(bytes[crc_offset + 3U])) << 24U);
    if (packet_crc32c(bytes.first(crc_offset)) != expected_crc) {
        throw std::runtime_error("GT64 CRC32C mismatch");
    }
    std::size_t offset = 0;
    if (std::to_integer<char>(bytes[offset++]) != 'G' || std::to_integer<char>(bytes[offset++]) != 'T' ||
        std::to_integer<char>(bytes[offset++]) != '6' || std::to_integer<char>(bytes[offset++]) != '4') {
        throw std::runtime_error("GT64 magic mismatch");
    }
    if (std::to_integer<std::uint8_t>(bytes[offset++]) != kVersion) {
        throw std::runtime_error("unsupported GT64 version");
    }
    const std::uint8_t flags = std::to_integer<std::uint8_t>(bytes[offset++]);
    const std::uint8_t count = std::to_integer<std::uint8_t>(bytes[offset++]);
    const std::uint8_t reserved = std::to_integer<std::uint8_t>(bytes[offset++]);
    if (flags != 0U || reserved != 0U || count > kMaxTopK) {
        throw std::runtime_error("invalid GT64 header flags");
    }
    const std::uint32_t payload_size = read_u32(bytes, offset);
    const std::uint32_t tail_bits = read_u32(bytes, offset);
    const std::uint32_t temperature_bits = read_u32(bytes, offset);
    const std::uint64_t rng_seed = read_u64(bytes, offset);
    if (payload_size != crc_offset - kHeaderSize || offset != kHeaderSize) {
        throw std::runtime_error("GT64 payload length mismatch");
    }
    ProbabilityPacket packet;
    packet.count = count;
    packet.tail_mass = std::bit_cast<float>(tail_bits);
    packet.temperature = std::bit_cast<float>(temperature_bits);
    packet.rng_seed = rng_seed;
    if (!std::isfinite(packet.tail_mass) || packet.tail_mass < 0.0F ||
        !std::isfinite(packet.temperature) || packet.temperature <= 0.0F) {
        throw std::runtime_error("invalid GT64 packet metadata");
    }
    const std::span<const std::byte> payload = bytes.subspan(kHeaderSize, payload_size);
    std::size_t payload_offset = 0;
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t delta = read_varint(payload, payload_offset);
        if (i != 0U && delta == 0U) {
            throw std::runtime_error("GT64 IDs are not strictly sorted");
        }
        if (i != 0U && previous > std::numeric_limits<std::uint32_t>::max() - delta) {
            throw std::runtime_error("GT64 ID overflow");
        }
        const std::uint32_t id = i == 0U ? delta : previous + delta;
        const std::uint16_t probability = read_u16(payload, payload_offset);
        const float probability_value = fp16_to_float(probability);
        if (!std::isfinite(probability_value) || probability_value < 0.0F) {
            throw std::runtime_error("invalid GT64 probability");
        }
        packet.entries[i] = PacketEntry{id, probability};
        previous = id;
    }
    if (payload_offset != payload.size()) {
        throw std::runtime_error("GT64 payload has trailing bytes");
    }
    return packet;
}

}  // namespace draft_sparse_gumbel_top64
