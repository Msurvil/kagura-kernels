// SPDX-License-Identifier: MIT
#pragma once

#include <wkv/projection.hpp>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace sample {

using namespace wkv;

// Portable deterministic corpus. Include both signed zeros, subnormals and
// the largest finite E4M3fn numbers without introducing NaNs into benchmarks.
struct Data {
    std::vector<std::uint8_t> codes, scales;
    std::vector<float> input, gate, residual, output;

    explicit Data(int m = max_tokens)
        : codes(weight_count), scales(scale_count), input(m * input_size),
          gate(m * hidden_size), residual(gate.size()), output(gate.size()) {}

    void generate(std::uint32_t state = 17) {
        const auto next = [&]() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        for (auto& code : codes) {
            code = static_cast<std::uint8_t>(next());
            if ((code & 127) == 127) --code;
        }
        for (auto& scale : scales) scale = static_cast<std::uint8_t>(116 + next() % 9);
        const auto value = [&]() {
            return static_cast<float>(static_cast<int>(next() % 8193) - 4096) / 4096.0f;
        };
        for (auto& x : input) x = value();
        for (auto& x : gate) x = 12.0f * value();
        for (auto& x : residual) x = value();
    }

    Request view(int m) {
        const auto n = static_cast<std::size_t>(m);
        const auto count = n * hidden_size;
        return {m, {codes, scales}, std::span(input).first(n * input_size),
                std::span(gate).first(count), std::span(residual).first(count),
                std::span(output).first(count)};
    }
};

inline void exact(std::span<const float> actual, std::span<const float> expected) {
    if (actual.size() != expected.size()) throw std::runtime_error("wrong output size");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto a = std::bit_cast<std::uint32_t>(actual[i]);
        const auto b = std::bit_cast<std::uint32_t>(expected[i]);
        if (a != b) {
            std::fprintf(stderr, "output[%zu] = %.9g (0x%08x), expected %.9g (0x%08x)\n",
                         i, actual[i], a, expected[i], b);
            throw std::runtime_error("bitwise parity failure");
        }
    }
}

}  // namespace sample
