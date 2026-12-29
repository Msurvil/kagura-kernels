#pragma once

#include <dual_moe/gemv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace fixture {

using namespace dual_moe;

// Deterministic across standard library implementations.
struct Generator {
    std::uint32_t state = 0x270bcd91u;
    std::uint32_t operator()() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

struct Data {
    Shape shape;
    std::vector<std::uint8_t> mx, iq;
    std::vector<float> input, output;
    std::vector<int> slots;

    explicit Data(Shape s)
        : shape(s), mx(s.n_core * mx_matrix_bytes), iq((s.experts - s.n_core) * iq_matrix_bytes),
          input(std::size_t(s.broadcast ? 1 : s.routes) * s.m * s.columns()),
          output(std::size_t(s.routes) * s.m * s.rows()) {
        Generator random;
        for (std::size_t i = 0; i < mx.size(); i += mx_bytes) {
            mx[i] = static_cast<std::uint8_t>(122 + random() % 7);
            for (int j = 1; j < mx_bytes; ++j) {
                mx[i + j] = static_cast<std::uint8_t>(random());
            }
        }
        for (std::size_t i = 0; i < iq.size(); i += iq_bytes) {
            iq[i] = static_cast<std::uint8_t>(random());
            const auto exponent = 0x2c + random() % 12;
            iq[i + 1] = static_cast<std::uint8_t>(exponent + (random() & 0x80));
            for (int j = 2; j < iq_bytes; ++j) {
                iq[i + j] = static_cast<std::uint8_t>(random());
            }
        }
        for (auto& v : input) {
            v = float(int(random() % 65537) - 32768) / 32768.0f;
        }
    }

    Batch batch() {
        return {shape, mx.empty() ? nullptr : mx.data(), iq.empty() ? nullptr : iq.data(),
                input.data(), output.data(), slots.empty() ? nullptr : slots.data()};
    }

    std::vector<float> oracle() {
        std::vector<float> values(output.size());
        Batch b = batch();
        b.output = values.data();
        if (!reference(b)) {
            throw std::runtime_error("invalid oracle input");
        }
        return values;
    }
};

// Check every vector independently. A high norm route cannot hide a bad one.
inline void check_parity(const Data& data, const std::vector<float>& expected) {
    const auto& s = data.shape;
    for (int r = 0; r < s.routes; ++r) {
        const int slot = data.slots.empty() ? r : data.slots[r];
        double min_cosine = 1.0;
        double max_relative_error = 0.0;
        for (int m = 0; m < s.m; ++m) {
            const std::size_t start = (std::size_t(r) * s.m + m) * s.rows();
            double aa = 0, bb = 0, ab = 0, err = 0;
            for (int j = 0; j < s.rows(); ++j) {
                const double a = expected[start + j];
                const double b = data.output[start + j];
                aa += a * a;
                bb += b * b;
                ab += a * b;
                err += (a - b) * (a - b);
            }
            if (aa == 0 && bb == 0) {
                continue;
            }
            const double cosine = ab / std::sqrt(aa * bb);
            const double relative_error = std::sqrt(err / aa);
            if (!(cosine >= 0.9995 && relative_error < 0.0001)) {
                std::fprintf(stderr, "route %d slot %d vector %d cosine %.12f relative L2 %.8g\n",
                             r, slot, m, cosine, relative_error);
                throw std::runtime_error("parity failure");
            }
            min_cosine = std::min(min_cosine, cosine);
            max_relative_error = std::max(max_relative_error, relative_error);
        }
        const char* label = slot < 0 || slot >= s.experts ? "masked" :
                            slot < s.n_core ? "MXFP4" : "IQ1_S";
        std::printf("M=%d route=%d slot=%d %s min_cosine=%.15f max_relative_L2=%.6g\n",
                    s.m, r, slot, label, min_cosine, max_relative_error);
    }
}

} // namespace fixture
