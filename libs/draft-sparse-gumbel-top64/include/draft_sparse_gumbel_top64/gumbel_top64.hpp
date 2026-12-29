#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace draft_sparse_gumbel_top64 {

inline constexpr std::size_t kMaxTopK = 64;
inline constexpr std::uint32_t kMaxVocabId = 0xFFFFFFFFu;

struct TopKResult {
    std::array<std::uint32_t, kMaxTopK> vocab_ids{};
    std::array<float, kMaxTopK> gumbel_scores{};
    std::size_t count = 0;
};

struct PacketEntry {
    std::uint32_t vocab_id = 0;
    std::uint16_t probability_fp16 = 0;
};

struct ProbabilityPacket {
    std::array<PacketEntry, kMaxTopK> entries{};
    std::uint8_t count = 0;
    float tail_mass = 0.0F;
    float temperature = 1.0F;
    std::uint64_t rng_seed = 0;
};

std::uint64_t splitmix64(std::uint64_t state) noexcept;
std::uint64_t splitmix64_at(std::uint64_t seed, std::uint64_t counter) noexcept;
double uniform01(std::uint64_t seed, std::uint64_t counter) noexcept;
double gumbel_noise(std::uint64_t seed, std::uint64_t counter) noexcept;

bool avx2_available() noexcept;

std::uint32_t sample_gumbel_max_scalar(std::span<const float> probabilities,
                                       std::uint64_t rng_seed);
std::uint32_t sample_gumbel_max(std::span<const float> probabilities,
                                std::uint64_t rng_seed);

TopKResult sample_gumbel_top_k_scalar(std::span<const float> probabilities,
                                      std::uint64_t rng_seed,
                                      std::size_t k = kMaxTopK);
TopKResult sample_gumbel_top_k(std::span<const float> probabilities,
                               std::uint64_t rng_seed,
                               std::size_t k = kMaxTopK);

ProbabilityPacket make_probability_packet(std::span<const float> probabilities,
                                          float temperature,
                                          std::uint64_t rng_seed,
                                          std::size_t top_k = kMaxTopK);

constexpr float fp16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits & 0x8000U)) << 16U;
    const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
    const std::uint32_t fraction = bits & 0x03FFU;
    std::uint32_t result = 0;
    if (exponent == 0U) {
        if (fraction == 0U) {
            result = sign;
        } else {
            std::uint32_t normalized = fraction;
            unsigned shift = 0;
            while ((normalized & 0x0400U) == 0U) {
                normalized <<= 1U;
                ++shift;
            }
            normalized &= 0x03FFU;
            const std::uint32_t exponent32 = 127U - 15U - shift + 1U;
            result = sign | (exponent32 << 23U) | (normalized << 13U);
        }
    } else if (exponent == 0x1FU) {
        result = sign | 0x7F800000U | (fraction << 13U);
    } else {
        result = sign | ((exponent + (127U - 15U)) << 23U) | (fraction << 13U);
    }
    return std::bit_cast<float>(result);
}

constexpr std::uint16_t float_to_fp16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xFFU;
    const std::uint32_t fraction = bits & 0x7FFFFFU;
    if (exponent == 0xFFU) {
        return static_cast<std::uint16_t>(sign | (fraction == 0U ? 0x7C00U : 0x7E00U));
    }
    const int adjusted = static_cast<int>(exponent) - 127 + 15;
    if (adjusted >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (adjusted <= 0) {
        if (adjusted < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        std::uint32_t mantissa = fraction | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - adjusted);
        std::uint32_t rounded = mantissa >> shift;
        const std::uint32_t remainder_mask = (1U << shift) - 1U;
        const std::uint32_t remainder = mantissa & remainder_mask;
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }
    std::uint32_t rounded_fraction = fraction >> 13U;
    const std::uint32_t remainder = fraction & 0x1FFFU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (rounded_fraction & 1U) != 0U)) {
        ++rounded_fraction;
        if (rounded_fraction == 0x400U) {
            rounded_fraction = 0;
            return static_cast<std::uint16_t>(sign | ((static_cast<unsigned>(adjusted) + 1U) << 10U));
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<unsigned>(adjusted) << 10U) |
                                      rounded_fraction);
}
float packet_probability_sum(const ProbabilityPacket& packet) noexcept;

std::vector<std::byte> encode_packet(const ProbabilityPacket& packet);
ProbabilityPacket decode_packet(std::span<const std::byte> bytes);
std::uint32_t packet_crc32c(std::span<const std::byte> bytes) noexcept;

}  // namespace draft_sparse_gumbel_top64
