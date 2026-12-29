#pragma once

#include <mxfp8/mxfp8.hpp>

namespace mxfp8::detail {

constexpr bool matches(std::size_t blocks, std::size_t elements) noexcept {
    return elements % block_size == 0 && elements / block_size == blocks;
}

template<Block (*Encode)(InputBlock) noexcept>
bool encode(std::span<const float> input, std::span<Block> output) noexcept {
    if (!matches(output.size(), input.size())) {
        return false;
    }
    for (auto& block : output) {
        block = Encode(input.first<block_size>());
        input = input.subspan(block_size);
    }
    return true;
}

template<void (*Decode)(const Block&, OutputBlock) noexcept>
bool decode(std::span<const Block> input, std::span<float> output) noexcept {
    if (!matches(input.size(), output.size())) {
        return false;
    }
    for (const auto& block : input) {
        Decode(block, output.first<block_size>());
        output = output.subspan(block_size);
    }
    return true;
}

} // namespace mxfp8::detail
