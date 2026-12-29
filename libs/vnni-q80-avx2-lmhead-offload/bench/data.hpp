// SPDX-License-Identifier: MIT
#pragma once

#include <lmhead/lmhead.hpp>

#include <type_traits>
#include <vector>

// Reproducible, finite inputs shared by the benchmark and parity tests.
struct Data {
    std::uint32_t seed = 0xa3d97cb1u;

    std::uint32_t next() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    }

    float sample() {
        return static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
    }

    template<class T>
    std::vector<T> rows(std::size_t count) {
        using namespace lmhead;
        if constexpr (std::is_same_v<T, Q8_0>) {
            std::vector<Q8_0> out(count * blocks_per_row);
            for (auto& b : out) {
                b.scale = static_cast<std::uint16_t>(0x1400 + (next() & 0x7ffu));
                for (auto& c : b.codes) c = static_cast<std::int8_t>(next() >> 24);
            }
            return out;
        } else {
            std::vector<T> out(count * hidden_size);
            for (auto& x : out) {
                if constexpr (std::is_same_v<T, float>) x = sample();
                else x.bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(sample() * 0.25f) >> 16);
            }
            return out;
        }
    }
};
