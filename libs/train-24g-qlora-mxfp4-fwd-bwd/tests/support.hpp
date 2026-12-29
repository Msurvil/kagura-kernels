#pragma once

#include "qlora/qlora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace test {

inline void require(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(expr) ::test::require(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline void near(double actual, double expected, double tolerance) {
    if (!(std::abs(actual - expected) <= tolerance * std::max(1., std::abs(expected)))) {
        std::fprintf(stderr, "got %.17g, expected %.17g, tolerance %.4g\n",
                     actual, expected, tolerance);
        std::abort();
    }
}

template<class T>
double widen(T value) {
    if constexpr (std::same_as<T, qlora::BFloat16>) return static_cast<float>(value);
    else return value;
}

template<qlora::Adapter T>
struct Fixture {
    using Real = qlora::Compute<T>;
    qlora::Shape shape;
    std::vector<qlora::Block> base;
    std::vector<T> a, b;
    std::vector<Real> x, y, dy, da, db, dx, scratch;

    explicit Fixture(qlora::Shape d, unsigned seed = 4261)
        : shape(d), base(d.n * d.blocks_per_row()), a(d.r * d.k), b(d.n * d.r),
          x(d.batch * d.k), y(d.batch * d.n), dy(y.size()), da(a.size()), db(b.size()),
          dx(x.size()), scratch(2 * d.batch * d.r) {
        std::mt19937 rng(seed);
        for (auto& block : base) {
            block.scale = static_cast<std::uint8_t>(122 + rng() % 6);
            for (auto& byte : block.data) byte = static_cast<std::uint8_t>(rng());
        }
        auto sample = [&] { return (static_cast<int>(rng() % 2001) - 1000) / Real{1703}; };
        for (auto& item : a) item = T(sample());
        for (auto& item : b) item = T(sample());
        for (auto& item : x) item = sample();
        for (auto& item : dy) item = sample();
    }

    qlora::Weights<T> weights() const { return {base, a, b}; }
    qlora::Gradients<Real> grads() { return {da, db, dx}; }

    void run(const qlora::Plan<T>& plan) {
        qlora::Workspace<Real> space(scratch);
        plan.forward(weights(), x, y, space);
        plan.backward(weights(), x, dy, grads(), space);
    }

    // Independent scalar interpretation of a single matrix entry for the tests.
    double entry(std::size_t i, std::size_t j) const {
        const auto& block = base[i * ((shape.k + 31) / 32) + j / 32];
        const auto byte = block.data[(j % 32) / 2];
        const auto code = j % 2 ? byte >> 4 : byte & 15;
        constexpr double values[]{0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
        return std::ldexp(values[code], block.scale - 127);
    }
};

} // namespace test
