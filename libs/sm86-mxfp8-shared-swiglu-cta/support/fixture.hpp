#pragma once

#include "mxfp8/swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace sample {
using namespace mxfp8;

inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct MatrixData {
    std::vector<std::uint8_t> values = std::vector<std::uint8_t>(elements);
    std::vector<std::uint8_t> exponents = std::vector<std::uint8_t>(scales, 127);
    Matrix view() const { return {values, exponents}; }
};

struct Fixture {
    MatrixData gate, up, down;
    std::vector<float> x = std::vector<float>(max_tokens * hidden);
    std::vector<float> y = std::vector<float>(max_tokens * hidden);
    std::vector<float> scratch = std::vector<float>(max_tokens * intermediate);

    Problem problem(int m) {
        const auto n = std::size_t(m) * hidden;
        return {m, std::span{x}.first(n), {gate.view(), up.view(), down.view()},
                std::span{y}.first(n)};
    }

    void randomize(std::uint32_t seed = 0x86a0512u) {
        auto next = [&] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return seed;
        };
        for (MatrixData* data : {&gate, &up, &down}) {
            for (auto& v : data->values) {
                auto code = static_cast<std::uint8_t>(next());
                v = (code & 127u) == 127 ? 0 : code;
            }
            for (auto& s : data->exponents)
                s = static_cast<std::uint8_t>(114 + next() % 3);
        }
        for (auto& v : x) v = static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
    }
};

inline std::vector<float> oracle(Fixture& data) {
    std::vector<float> result(data.y.size());
    auto p = data.problem(max_tokens);
    p.output = result;
    require(reference(p), "invalid oracle problem");
    return result;
}

// Check each token independently so high-norm rows cannot hide a mismatch.
inline void compare(std::span<const float> actual, std::span<const float> expected,
                    const char* label) {
    require(!actual.empty() && actual.size() % hidden == 0 &&
            expected.size() >= actual.size(), "bad comparison lengths");
    double min_cosine = 1.0, max_error = 0;
    for (std::size_t base = 0; base < actual.size(); base += hidden) {
        double dot = 0, norm = 0, ref = 0, diff = 0;
        for (int h = 0; h < hidden; ++h) {
            const double a = actual[base + h], b = expected[base + h];
            dot += a * b;
            norm += a * a;
            ref += b * b;
            diff += (a - b) * (a - b);
        }
        const double cos = ref == 0 && norm == 0 ? 1 : dot / std::sqrt(ref * norm);
        const double error = ref == 0 ? std::sqrt(diff) : std::sqrt(diff / ref);
        require(cos > 0.9999 && error < 0.0002, "cosine or relative L2 out of bounds");
        min_cosine = std::min(min_cosine, cos);
        max_error = std::max(max_error, error);
    }
    std::printf("%s M=%zu min cosine=%.12f max relative L2=%.8g\n",
                label, actual.size() / hidden, min_cosine, max_error);
}

} // namespace sample
