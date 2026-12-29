#pragma once

#include <mxqkv/mxqkv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

inline void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

struct Outputs {
    std::vector<float> q, key, v;
    explicit Outputs(int m) : q(m * mxqkv::nq), key(m * mxqkv::nkv), v(m * mxqkv::nkv) {}
    bool operator==(const Outputs&) const = default;
};

struct Inputs {
    std::vector<std::uint8_t> values, scales;
    std::vector<float> x;

    explicit Inputs(int m)
        : values(mxqkv::value_count), scales(mxqkv::scale_count, 127), x(m * mxqkv::k) {}

    mxqkv::Gemv problem(int m, Outputs& out) const {
        return {m, values, scales, x, out.q, out.key, out.v};
    }

    // Use the same finite corpus on every platform, including subnormals.
    void randomize() {
        std::uint32_t state = 0x86f81234u;
        const auto next = [&] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        for (auto& b : values) {
            const auto r = next();
            b = static_cast<std::uint8_t>((r & 128u) | ((r >> 8) % 127u));
        }
        for (auto& s : scales) {
            s = static_cast<std::uint8_t>(115u + next() % 10u);
        }
        for (auto& a : x) {
            a = static_cast<float>(next() & 65535u) / 32768.0f - 1.0f;
        }
    }
};

inline double verify(const Outputs& actual, const Outputs& expected, int m) {
    double minimum = 1.0;
    const auto compare = [&](const auto& a, const auto& b, int width, const char* name) {
        for (int token = 0; token < m; ++token) {
            double dot = 0, aa = 0, bb = 0, error = 0;
            for (int i = token * width; i < (token + 1) * width; ++i) {
                const double x = a[i], y = b[i];
                dot += x * y;
                aa += x * x;
                bb += y * y;
                error += (x - y) * (x - y);
            }
            const double cosine = dot / std::sqrt(aa * bb);
            const double relative = std::sqrt(error / bb);
            if (!(cosine > 0.9999 && relative < 0.0001)) {
                std::fprintf(stderr, "%s M=%d token=%d cosine=%.12f relative L2=%.9g\n",
                             name, m, token, cosine, relative);
                std::exit(EXIT_FAILURE);
            }
            minimum = std::min(minimum, cosine);
        }
    };
    compare(actual.q, expected.q, mxqkv::nq, "Q");
    compare(actual.key, expected.key, mxqkv::nkv, "K");
    compare(actual.v, expected.v, mxqkv::nkv, "V");
    return minimum;
}

inline double logical_bytes(int m) {
    return static_cast<double>(mxqkv::value_count + mxqkv::scale_count +
                               sizeof(float) * m * (mxqkv::k + mxqkv::rows));
}

} // namespace test
