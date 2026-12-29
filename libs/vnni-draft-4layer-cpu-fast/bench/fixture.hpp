#pragma once

#include <vnni_draft/draft.hpp>

#include <cmath>

namespace fixture {

// Deterministic, dense, nonzero-scale synthetic weights. No RNG setup is timed.
inline void fill(vnni_draft::Model& model, std::uint32_t seed = 4291) {
    auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto matrix = [&](vnni_draft::Matrix& m, int shift, bool embedding = false) {
        const auto exponent = 127 + shift - (embedding ? 0 :
            static_cast<int>(std::round(0.5 * std::log2(static_cast<double>(m.columns())))));
        for (std::size_t row = 0; row < m.rows(); ++row) {
            for (auto& block : m.row(row)) {
                block.exponent = static_cast<std::uint8_t>(exponent - (next() & 1));
                for (std::size_t i = 0; i < 16; i += 4) {
                    const auto bits = next();
                    for (std::size_t j = 0; j < 4; ++j)
                        block.packed[i + j] = static_cast<std::uint8_t>(bits >> (8 * j));
                }
            }
        }
    };
    auto norm = [&](std::vector<float>& gain) {
        for (auto& v : gain) v = 0.75f + static_cast<float>(next() & 255) / 512.0f;
    };

    matrix(model.embedding, -1, true);
    for (auto& layer : model.layers) {
        norm(layer.attention_norm);
        matrix(layer.qkv, -2);
        matrix(layer.output, -2);
        norm(layer.ffn_norm);
        matrix(layer.gate, -2);
        matrix(layer.up, -2);
        matrix(layer.down, -2);
    }
    norm(model.final_norm);
    matrix(model.head, 0);
}

} // namespace fixture
