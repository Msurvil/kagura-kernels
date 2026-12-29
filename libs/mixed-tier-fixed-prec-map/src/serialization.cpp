#include "internal.hpp"

#include <algorithm>
#include <cstring>

namespace fpm {
namespace {

constexpr std::size_t fixed_size = 16;
constexpr std::size_t digest_size = Fingerprint{}.size();
constexpr std::size_t trailer_size = digest_size + 4;
using Header = std::array<std::uint8_t, fixed_size + 16 * 8>;

constexpr std::size_t header_size(std::size_t tiers) noexcept {
    return fixed_size + tiers * 8;
}

template<class UInt>
void put(std::span<std::uint8_t> out, std::size_t offset, UInt value) noexcept {
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        out[offset + i] = static_cast<std::uint8_t>(value >> (8 * i));
    }
}

template<class UInt>
UInt get(detail::Bytes in, std::size_t offset) noexcept {
    UInt value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        value |= UInt{in[offset + i]} << (8 * i);
    }
    return value;
}

Header make_header(std::uint32_t layers, std::uint32_t experts, detail::Costs costs) noexcept {
    Header header{'F', 'P', 'M', '1', detail::bits_for(costs.size()),
                  static_cast<std::uint8_t>(costs.size()), 0, 0};
    put(header, 8, layers);
    put(header, 12, experts);
    for (std::size_t t = 0; t < costs.size(); ++t) {
        put(header, fixed_size + t * 8, costs[t]);
    }
    return header;
}

} // namespace

Fingerprint detail::fingerprint(std::uint32_t layers, std::uint32_t experts, Costs costs,
                                Bytes payload) {
    const auto header = make_header(layers, experts, costs);
    return sha256(Bytes{header}.first(header_size(costs.size())), payload);
}

std::vector<std::uint8_t> FixedPrecisionMap::serialize() const {
    const auto header = make_header(layers_, experts_, tier_bytes());
    const auto start = header_size(tiers_);
    const auto size = detail::payload_size(layers_, experts_, tiers_);
    std::vector<std::uint8_t> data(start + size + trailer_size);
    std::memcpy(data.data(), header.data(), start);
    for (std::size_t i = 0; i < size; ++i) {
        const auto word = static_cast<std::uint32_t>(words_.get()[i / 4]);
        data[start + i] = static_cast<std::uint8_t>(word >> (8 * (i % 4)));
    }
    std::memcpy(data.data() + start + size, digest_.data(), digest_size);
    const auto crc_offset = data.size() - 4;
    put(data, crc_offset, detail::crc32c(detail::Bytes{data}.first(crc_offset)));
    return data;
}

FixedPrecisionMap FixedPrecisionMap::deserialize(detail::Bytes data) {
    if (data.size() < fixed_size + trailer_size || std::memcmp(data.data(), "FPM1", 4) != 0) {
        throw std::invalid_argument("FPM1 header missing or unsupported");
    }
    const auto bits = data[4];
    const auto tiers = data[5];
    const auto layers = get<std::uint32_t>(data, 8);
    const auto experts = get<std::uint32_t>(data, 12);
    const auto start = header_size(tiers);
    const auto size = detail::payload_size(layers, experts, tiers);
    if (bits != detail::bits_for(tiers) || data[6] != 0 || data[7] != 0 ||
        data.size() != start + size + trailer_size) {
        throw std::invalid_argument("FPM1 noncanonical header or size");
    }
    const auto crc_offset = data.size() - 4;
    if (get<std::uint32_t>(data, crc_offset) != detail::crc32c(data.first(crc_offset))) {
        throw std::invalid_argument("FPM1 CRC32C mismatch");
    }
    const auto payload = data.subspan(start, size);
    const auto used = (std::uint64_t{layers} * experts * bits) % 8;
    if (used && (payload.back() >> used) != 0) {
        throw std::invalid_argument("FPM1 nonzero padding");
    }
    const auto digest = detail::sha256(data.first(start + size));
    if (std::memcmp(digest.data(), data.data() + start + size, digest_size) != 0) {
        throw std::invalid_argument("FPM1 SHA-256 mismatch");
    }
    std::array<std::uint64_t, 16> costs{};
    for (std::size_t t = 0; t < tiers; ++t) {
        costs[t] = get<std::uint64_t>(data, fixed_size + 8 * t);
    }
    return FixedPrecisionMap(layers, experts, detail::Costs{costs}.first(tiers), payload, {}, digest);
}

} // namespace fpm
