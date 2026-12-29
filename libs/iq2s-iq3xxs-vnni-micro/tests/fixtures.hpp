#pragma once

#include "iq/micro.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace fixtures {
using namespace iq;

struct Random {
    std::uint32_t state;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

template<class Block>
auto weights(std::size_t count, unsigned seed) {
    Random rng{seed};
    std::vector<Block> blocks(count);
    constexpr std::uint16_t scales[]{0x0e13, 0x9021, 0x1180, 0x8001, 0x0000, 0x0af1, 0x0c00};
    for (std::size_t k = 0; k < count; ++k) {
        auto* bytes = reinterpret_cast<unsigned char*>(&blocks[k]);
        for (std::size_t i = 2; i < sizeof(Block); ++i) {
            bytes[i] = static_cast<unsigned char>(rng.next());
        }
        blocks[k].d = scales[k % std::size(scales)];
    }
    return blocks;
}

inline auto activations(std::size_t count) {
    Random rng{571};
    std::vector<BlockQ8K> input(count);
    for (std::size_t k = 0; k < count; ++k) {
        input[k].d = (k % 2 ? -0.00017f : 0.00021f) * float(k + 1);
        for (std::size_t i = 0; i < QK_K; ++i) {
            const auto byte = static_cast<std::uint8_t>(rng.next());
            input[k].qs[i] = i % 7 ? std::bit_cast<std::int8_t>(byte) : std::int8_t{-128};
        }
    }
    return input;
}

template<class Block>
MatrixView view(const std::vector<Block>& blocks, std::size_t rows, std::size_t cols) {
    return {std::span<const Block>{blocks}, rows, cols};
}
} // namespace fixtures
