// SPDX-License-Identifier: MIT
#pragma once
#include <mpram/pool.hpp>
#include <array>
#include <vector>

namespace fixture {
using namespace mpram;
inline constexpr std::array formats{Format::MXFP4, Format::IQ2_XXS, Format::IQ1_S};

struct Random {
    std::uint32_t state = 28617;
    std::uint32_t operator()() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

inline std::vector<float> activations(std::size_t n, Random& rng) {
    std::vector<float> v(n);
    for (float& f : v) f = (int(rng() % 2001) - 1000) / 1000.0f;
    return v;
}

inline void fill(std::span<unsigned char> bytes, Format f, Random& rng) {
    for (auto& byte : bytes) byte = static_cast<unsigned char>(rng() >> 24);
    const auto block = row_bytes(f, f == Format::MXFP4 ? 32 : 256);
    for (std::size_t i = 0; i < bytes.size(); i += block) {
        if (f == Format::MXFP4)
            bytes[i] = static_cast<unsigned char>(119 + rng() % 3);
        else // Positive, finite binary16 scales with random mantissas.
            bytes[i+1] = static_cast<unsigned char>((f == Format::IQ2_XXS ? 0x0a : 0x16) + rng() % 4);
    }
}

struct Expert {
    Format format;
    std::vector<unsigned char> gate_up, down;

    Expert(Format f, std::size_t h, std::size_t i, Random& rng)
        : format(f), gate_up(2 * i * row_bytes(f, h)), down(h * row_bytes(f, i)) {
        fill(gate_up, f, rng);
        fill(down, f, rng);
    }
    ExpertSlotView view(std::size_t token = 0) const {
        return {format, gate_up.data(), down.data(), token};
    }
    std::size_t bytes() const { return gate_up.size() + down.size(); }
};
} // namespace fixture
