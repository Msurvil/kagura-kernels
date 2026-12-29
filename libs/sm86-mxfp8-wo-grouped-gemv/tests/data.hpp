// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp8/gemv.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace test {

inline void equal(float got, float expected, std::size_t index) {
    const auto bits = [](float f) { return std::bit_cast<std::uint32_t>(f); };
    if (bits(got) != bits(expected) && !(std::isnan(got) && std::isnan(expected))) {
        std::ostringstream message;
        message << "Mismatch at " << index << std::hex << ": got 0x" << bits(got)
                << ", expected 0x" << bits(expected);
        throw std::runtime_error(message.str());
    }
}

struct Random {
    std::uint32_t state = 0xa7d4163bu;

    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    float sample() {
        return static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
    }
};

struct GroupData {
    std::vector<std::uint8_t> w, scales;
    std::vector<float> x;

    GroupData(mxfp8::Shape s, std::size_t k)
        : w(s.n * k), scales(w.size() / 32, 127), x(s.m * k) {}

    mxfp8::Group view() const { return {w.data(), scales.data(), x.data()}; }

    void fill(Random& rng) {
        for (auto& v : w) {
            v = static_cast<std::uint8_t>(rng.next());
            if ((v & 127) == 127) {
                --v;
            }
        }
        for (auto& scale : scales) {
            scale = static_cast<std::uint8_t>(117 + rng.next() % 12);
        }
        for (auto& v : x) {
            v = rng.sample();
        }
    }
};

struct Data {
    mxfp8::Shape shape;
    GroupData a, b;
    std::vector<float> residual, y, scratch;

    explicit Data(mxfp8::Shape s)
        : shape(s), a(s, s.k_a), b(s, s.k_b),
          residual(static_cast<std::size_t>(s.m) * s.n), y(residual.size()),
          scratch(2 * y.size()) {}

    void randomize() {
        Random rng;
        a.fill(rng);
        b.fill(rng);
        for (auto& v : residual) {
            v = rng.sample();
        }
    }

    mxfp8::Problem view() {
        return {shape, a.view(), b.view(), residual.data(), y.data()};
    }
};

inline Data all_products() {
    Data d({1, 65536, 32, 32});
    d.a.x[0] = 1.0f;
    for (int i = 0; i < d.shape.n; ++i) {
        d.a.w[32 * i] = static_cast<std::uint8_t>(i);
        d.a.scales[i] = static_cast<std::uint8_t>(i / 256);
    }
    return d;
}

} // namespace test
