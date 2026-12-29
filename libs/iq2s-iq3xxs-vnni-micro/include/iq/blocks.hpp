#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace iq {

inline constexpr std::size_t QK_K = 256;

struct BlockIQ2XS {
    std::uint16_t d;
    std::uint16_t qs[32];
    std::uint8_t scales[8];
};

struct BlockIQ2S {
    std::uint16_t d;
    std::uint8_t qs[64];
    std::uint8_t qh[8];
    std::uint8_t scales[8];
};

struct BlockIQ3XXS {
    std::uint16_t d;
    std::uint8_t qs[96];
};

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[QK_K / 16];
};

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(BlockIQ2XS) == 74 && offsetof(BlockIQ2XS, qs) == 2 &&
              offsetof(BlockIQ2XS, scales) == 66);
static_assert(sizeof(BlockIQ2S) == 82 && offsetof(BlockIQ2S, qs) == 2 &&
              offsetof(BlockIQ2S, qh) == 66 && offsetof(BlockIQ2S, scales) == 74);
static_assert(sizeof(BlockIQ3XXS) == 98 && offsetof(BlockIQ3XXS, qs) == 2);
static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, qs) == 4 &&
              offsetof(BlockQ8K, bsums) == 260);

} // namespace iq
