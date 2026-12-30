#pragma once

#include <kquant/kquant.hpp>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace sample {

template<kquant::Weight W>
constexpr unsigned levels = std::same_as<W, kquant::SB4> ? 16 : std::same_as<W, kquant::SB5> ? 32 : 64;

template<kquant::Weight W>
struct Data {
    kquant::Shape shape;
    std::vector<W> weights;
    std::vector<float> input;
    std::vector<kquant::Q8_1> q;
    std::vector<float> result;

    explicit Data(kquant::Shape s, unsigned seed = 7321)
        : shape(s), weights(s.rows * (s.columns / 256)), input(s.tokens * s.columns),
          q(input.size() / 32), result(s.rows * s.tokens) {
        std::mt19937 rng(seed);
        for (auto& w : weights) {
            std::array<std::uint8_t, 256> codes;
            for (auto& c : codes) c = std::uint8_t(rng() % levels<W>);
            if (!kquant::pack_codes(w, codes)) throw std::logic_error("Bad generator");
            w.scale = float(4 + rng() % 5) / (levels<W> * 4096.f);
            if constexpr (!std::same_as<W, kquant::SB6>) w.min_scale = w.scale * (levels<W> - 1) / 2;
            for (int g = 0; g < 8; ++g) {
                if constexpr (std::same_as<W, kquant::SB6>)
                    w.scales[g] = std::int8_t(int(rng() % 255) - 127);
                else {
                    w.scales[g] = std::uint8_t(32 + rng() % 192);
                    w.mins[g] = std::uint8_t(w.scales[g] + int(rng() % 31) - 15);
                }
            }
        }
        for (auto& v : input) v = float(int(rng() % 20001) - 10000) * .0001f;
        for (std::size_t i = 0; i < q.size(); ++i)
            q[i] = kquant::quantize(std::span<const float, 32>(input.data() + 32 * i, 32));
    }
    void run(kquant::Engine& engine, kquant::Backend b) {
        engine.gemv<W>(shape, weights, q, result, b);
    }
};

inline double cosine(std::span<const float> x, std::span<const float> y) {
    double xy = 0, xx = 0, yy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        xy += double(x[i]) * y[i];
        xx += double(x[i]) * x[i];
        yy += double(y[i]) * y[i];
    }
    return xy / std::sqrt(xx * yy);
}

} // namespace sample
