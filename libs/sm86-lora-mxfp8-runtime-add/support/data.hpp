#pragma once

#include "sm86_lora/runtime.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace sample {

using namespace sm86_lora;

inline constexpr std::array ranks{8, 16, 32, 64};

// Identical finite inputs on every platform, including all E4M3FN magnitudes.
struct Problem {
    std::vector<std::uint8_t> weights, scales;
    std::vector<float> x, a, b, y;

    explicit Problem(int m = max_batch)
        : weights(weight_bytes), scales(scale_bytes), x(m * K),
          a(max_rank * K), b(N * max_rank), y(m * N) {
        std::uint32_t state = 0x93b13ac5U;
        const auto next = [&state] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        for (auto& w : weights) {
            w = static_cast<std::uint8_t>(next());
            if ((w & 127) == 127) --w;
        }
        for (auto& s : scales) s = static_cast<std::uint8_t>(113 + next() % 5);
        const auto random_float = [&next] {
            return static_cast<float>(static_cast<int>(next() >> 16) - 32768) / 32768.0f;
        };
        for (auto& v : x) v = random_float();
        for (auto& v : a) v = random_float() * 0.04f;
        for (auto& v : b) v = random_float() * 0.12f;
    }

    Layer layer(int m) {
        return {m, x.data(), weights.data(), scales.data(), y.data()};
    }

    Adapter adapter(int rank, float scale = 0.5f) const {
        return {a.data(), b.data(), rank, scale};
    }
};

} // namespace sample
