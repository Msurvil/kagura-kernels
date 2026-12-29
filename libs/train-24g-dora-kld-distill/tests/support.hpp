#pragma once

#include "dora/distill.hpp"
#include "dora/dora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace test {

using Values = std::vector<double>;
using Ids = std::vector<std::size_t>;

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) failed check %s\n", file, line, condition);
    std::exit(1);
}

#define CHECK(expr) do { if (!(expr)) test::fail(#expr, __FILE__, __LINE__); } while (false)

inline void close(double actual, double expected, double tolerance = 2e-13) {
    if (!(std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected)))) {
        std::fprintf(stderr, "got %.17g, expected %.17g, tolerance %.3g\n",
                     actual, expected, tolerance);
        std::exit(1);
    }
}

template<class Exception = std::invalid_argument, class F>
void rejects(F operation) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    fail("expected exception", __FILE__, __LINE__);
}

struct Random {
    std::uint32_t state = 8359;
    std::uint32_t next() {
        state = state * 1664525U + 1013904223U;
        return state;
    }
    double sample() { return static_cast<double>(next()) * 0x1p-31 - 1.0; }
    void fill(Values& v, double factor = 1.0) {
        for (auto& x : v) x = sample() * factor;
    }
};

struct Model {
    std::size_t n, o, r;
    double scale = 0.7;
    Values base, b, a, m, x, y, dy, scratch, dm, da, db, dx;

    Model(std::size_t inputs, std::size_t outputs, std::size_t rank)
        : n(inputs), o(outputs), r(rank), base(n * o), b(n * r), a(r * o), m(o),
          x(n), y(o), dy(o), scratch(n), dm(o), da(r * o), db(n * r), dx(n) {
        Random gen;
        gen.fill(base);
        gen.fill(b, 0.5);
        gen.fill(a, 0.5);
        gen.fill(m);
        gen.fill(x);
        gen.fill(dy);
    }
    dora::Weights weights() const { return {n, o, r, scale, base, b, a, m}; }
    dora::Gradients gradients() { return {dm, da, db, dx}; }
    void project(dora::Backend backend = dora::Backend::automatic) {
        dora::forward(weights(), x, y, scratch, backend);
    }
    void differentiate(dora::NormGradient norm = dora::NormGradient::exact,
                       dora::Backend backend = dora::Backend::automatic) {
        dora::backward(weights(), x, dy, gradients(), scratch, norm, backend);
    }
};

struct Distribution {
    Values logits, gradient, probabilities;
    Ids ids;
    double tail;

    Distribution(std::size_t n, std::size_t k, double range = 3.0)
        : logits(n), gradient(n), probabilities(k), ids(n), tail(k < n ? 0.24 : 0.0) {
        Random gen;
        gen.fill(logits, range);
        std::iota(ids.begin(), ids.end(), std::size_t{0});
        for (std::size_t i = 0; i < k; ++i) {
            std::swap(ids[i], ids[i + gen.next() % (n - i)]);
            probabilities[i] = 1.0 + gen.sample();
        }
        ids.resize(k);
        const auto total = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
        for (auto& p : probabilities) p *= (1.0 - tail) / total;
    }
    dora::Teacher teacher() const { return {ids, probabilities, tail}; }
    dora::Loss evaluate(dora::LossOptions options = {},
                        dora::Backend backend = dora::Backend::automatic) {
        return dora::distill(teacher(), logits, gradient, options, backend);
    }
};

} // namespace test
