#pragma once

#include "iq/blocks.hpp"
#include "iq/codebooks.hpp"

#include <cstring>

namespace iq::detail {

// The two IQ2 multipliers are (n + 1/2) / 4. IQ3 uses (n + 1/2) / 2
// across the whole group. Factor out the common power of two per block.
struct Multipliers {
    int low;
    int high;
};

struct Octet {
    std::uint64_t magnitudes;
    std::uint8_t mask;
};

struct IQ2 {
    static constexpr float normalization = 1.0f / 8;

    template<class Block>
    static unsigned metadata(const Block& block, unsigned g) noexcept {
        return block.scales[g];
    }

    static Multipliers multipliers(unsigned scale) noexcept {
        return {2 * int(scale & 15) + 1, 2 * int(scale >> 4) + 1};
    }
};

template<class Block>
struct Traits;

template<>
struct Traits<BlockIQ2XS> : IQ2 {
    using Block = BlockIQ2XS;

    static Octet lookup(const Block& block, unsigned g, unsigned j, unsigned) noexcept {
        const auto code = block.qs[4 * g + j];
        return {std::bit_cast<std::uint64_t>(iq2xs_grid[code & 511]), even_signs[code >> 9]};
    }
};

template<>
struct Traits<BlockIQ2S> : IQ2 {
    using Block = BlockIQ2S;

    static Octet lookup(const Block& block, unsigned g, unsigned j, unsigned) noexcept {
        const unsigned i = 4 * g + j;
        const unsigned high = (block.qh[g] >> (2 * j)) & 3;
        const unsigned code = block.qs[i] | (high << 8);
        return {std::bit_cast<std::uint64_t>(iq2s_grid[code]), block.qs[32 + i]};
    }
};

template<>
struct Traits<BlockIQ3XXS> {
    using Block = BlockIQ3XXS;
    static constexpr float normalization = 1.0f / 4;

    static unsigned metadata(const Block& block, unsigned g) noexcept {
        std::uint32_t word;
        // d puts this little-endian word at offset 66, potentially unaligned.
        std::memcpy(&word, block.qs + 64 + 4 * g, sizeof(word));
        return word;
    }

    static Multipliers multipliers(unsigned word) noexcept {
        const int value = 2 * int(word >> 28) + 1;
        return {value, value};
    }

    static Octet lookup(const Block& block, unsigned g, unsigned j, unsigned word) noexcept {
        const auto* codes = block.qs + 8 * g + 2 * j;
        const auto lo = std::bit_cast<std::uint32_t>(iq3xxs_grid[codes[0]]);
        const auto hi = std::bit_cast<std::uint32_t>(iq3xxs_grid[codes[1]]);
        return {lo | (std::uint64_t{hi} << 32), even_signs[(word >> (7 * j)) & 127]};
    }
};

} // namespace iq::detail
