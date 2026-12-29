#pragma once

#include <mxfp8/mxfp8.hpp>
#include <array>
#include <vector>

namespace support {

constexpr int target_k = 5120;
constexpr std::array target_n{5120, 6144, 1536};
constexpr std::array bench_m{1, 4, 5, 8};

// Reproducible finite data with varying signs, exponents and block scales.
struct Problem {
    mxfp8::Shape shape;
    std::vector<mxfp8::Byte> weights, scales;
    std::vector<float> x, y, residual;

    explicit Problem(mxfp8::Shape s)
        : shape(s), weights(static_cast<std::size_t>(s.n) * s.k),
          scales(weights.size() / 32), x(static_cast<std::size_t>(s.m) * s.k),
          y(static_cast<std::size_t>(s.m) * s.n), residual(y.size()) {
        std::uint32_t state = 0x2157413u;
        auto next = [&] {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        };
        for (auto& w : weights) {
            const auto bits = next();
            w = static_cast<mxfp8::Byte>((bits & 128u) | ((bits >> 8) % 127u));
        }
        for (auto& e : scales) e = static_cast<mxfp8::Byte>(116 + next() % 4);
        for (auto& v : x) v = static_cast<float>(next()) * 0x1p-26f - 0.125f;
        for (auto& r : residual) r = static_cast<float>(next()) * 0x1p-23f - 1.0f;
    }

    void reference(bool fused = false) {
        mxfp8::gemv_reference(shape, weights, scales, x, y,
                              fused ? std::span(residual) : std::span<float>{});
    }

    double gb_per_second(double us) const {
        const auto bytes = weights.size() + scales.size() + sizeof(float) * (x.size() + y.size());
        return static_cast<double>(bytes) / (us * 1000.0);
    }
};

} // namespace support
