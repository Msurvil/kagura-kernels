// SPDX-License-Identifier: MIT
#pragma once

#include <mhc/fused.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sample {

using BF = mhc::BFloat16;
inline constexpr int layers = 40;
inline constexpr mhc::Config bench_config{1, 5120, 8};
inline constexpr int batches[]{1, 4, 5, 8};
inline constexpr int widths[]{256, 2048, 5120};

// Small deterministic inputs shared by the parity tests and benchmarks.
struct Generator {
    std::uint32_t state = 12345;
    float operator()() {
        state = state * 1664525U + 1013904223U;
        return float(int(state >> 16) - 32768) / 32768.f;
    }
};

template<class T>
struct Data {
    using R = mhc::Compute<T>;
    mhc::Config config;
    mhc::Layer<R> layer{
        {}, {R(0.5), R(-0.125), R(0.25), R(0.375)},
        {R(0.03125), R(-0.0625), R(0.125), R(0.0625)}};
    std::vector<T> x, weight, branch;

    explicit Data(mhc::Config c)
        : config(c), x(c.m * 4 * c.h), weight(c.h), branch(c.m * c.h) {
        Generator random;
        for (auto& v : layer.logits.data) v = R(random());
        for (auto& v : x) v = T(random());
        for (auto& v : weight) v = T(1.f + 0.5f * random());
        for (auto& v : branch) v = T(random());
    }
};

template<class T>
struct Result {
    mhc::Matrix<mhc::Compute<T>> matrix;
    std::vector<T> norm, y;
    explicit Result(mhc::Config c) : norm(c.m * c.h), y(c.m * 4 * c.h) {}

    mhc::Pre<T> pre(const Data<T>& d) {
        return {d.x.data(), d.weight.data(), norm.data(), &matrix};
    }
    mhc::Post<T> post(const Data<T>& d) {
        return {d.x.data(), d.branch.data(), y.data(), &matrix};
    }
};

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class T>
double max_error(const std::vector<T>& a, const std::vector<T>& b) {
    require(a.size() == b.size(), "size mismatch");
    double error = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = std::abs(double(mhc::Compute<T>(a[i])) - double(mhc::Compute<T>(b[i])));
        require(std::isfinite(diff), "nonfinite output");
        error = std::max(error, diff);
    }
    return error;
}

template<class R>
double marginal_error(const mhc::Matrix<R>& matrix) {
    double worst = 0;
    for (int i = 0; i < 4; ++i) {
        double row = 0, col = 0;
        for (int j = 0; j < 4; ++j) {
            const double v = matrix.data[4 * i + j];
            require(std::isfinite(v) && v >= 0, "invalid matrix entry");
            row += v;
            col += matrix.data[4 * j + i];
        }
        worst = std::max({worst, std::abs(row - 1), std::abs(col - 1)});
    }
    return worst;
}

}  // namespace sample
