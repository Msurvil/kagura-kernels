#pragma once

#include <fpm/fixed_precision_map.hpp>

#include <cstddef>
#include <stdexcept>

namespace fpm::detail {

using Bytes = std::span<const std::uint8_t>;
using Costs = std::span<const std::uint64_t>;

constexpr std::uint8_t bits_for(std::size_t tiers) noexcept {
    return tiers <= 4 ? 2 : 4;
}

inline std::size_t payload_size(std::uint32_t layers, std::uint32_t experts, std::size_t tiers) {
    const auto cells = std::uint64_t{layers} * experts;
    if (cells == 0 || cells > std::numeric_limits<std::uint32_t>::max() ||
        tiers == 0 || tiers > 16) {
        throw std::invalid_argument("FPM requires 1..2^32-1 entries and 1..16 tiers");
    }
    return static_cast<std::size_t>((cells * bits_for(tiers) + 7) / 8);
}

[[nodiscard]] std::uint32_t crc32c(Bytes data) noexcept;
[[nodiscard]] Fingerprint sha256(Bytes prefix, Bytes data = {}) noexcept;
[[nodiscard]] Fingerprint fingerprint(std::uint32_t layers, std::uint32_t experts,
                                      Costs costs, Bytes payload);

#ifdef FPM_WITH_AVX2
void gather_avx2(const int* words, std::uint32_t experts, std::uint8_t bits,
                 const Expert* keys, Tier* results, std::size_t count) noexcept;
#endif

} // namespace fpm::detail
