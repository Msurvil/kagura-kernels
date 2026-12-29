#include "support.hpp"

#include <bit>

using namespace test;

namespace {

// Target has d prescribed nonzero singular values spaced geometrically.
Buffer target_matrix(size_t m, size_t n, size_t d, double condition) {
    Buffer target(m * n);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double entry = 0;
            for (size_t k = 0; k < d; ++k) {
                const double sigma = std::pow(condition, -static_cast<double>(k) / (d - 1));
                entry += (std::popcount((i ^ j) & k) % 2 == 0) ? sigma : -sigma;
            }
            target[i * n + j] = static_cast<float>(entry / std::sqrt(static_cast<double>(m * n)));
        }
    }
    return target;
}

void train(size_t m, size_t n, double condition) {
    const auto d = std::min(m, n);
    const auto target = target_matrix(m, n, d, condition);
    auto left = random_buffer(m * d, 217);
    auto right = random_buffer(d * n, 859);
    for (auto& x : left) {
        x *= 0.15f;
    }
    for (auto& x : right) {
        x *= 0.15f;
    }

    muon::Workspace fit_left(m, d), fit_right(d, n), predict(m, n);
    Buffer vl(m * d), vr(d * n), gl(m * d), gr(d * n), prediction(m * n);
    predict.gemm(left, right, prediction, d);
    const auto initial = test::distance(prediction, target);
    constexpr int iterations = 500;
    for (int t = 0; t < iterations; ++t) {
        std::fill(gl.begin(), gl.end(), 0.0f);
        std::fill(gr.begin(), gr.end(), 0.0f);
        // Differentiate half the squared reconstruction error at the same
        // pair of factors before changing either one.
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                const float residual = prediction[i * n + j] - target[i * n + j];
                for (size_t k = 0; k < d; ++k) {
                    gl[i * d + k] += residual * right[k * n + j];
                    gr[k * n + j] += residual * left[i * d + k];
                }
            }
        }
        const float remaining = 1.0f - static_cast<float>(t) / iterations;
        const muon::Options opt{0.015f * remaining * remaining, 0.8f};
        fit_left.step(left, gl, vl, opt);
        fit_right.step(right, gr, vr, opt);
        predict.gemm(left, right, prediction, d);
    }
    const double final_error = test::distance(prediction, target);
    std::cout << m << 'x' << n << " condition " << condition << " error "
              << initial << " -> " << final_error << '\n';
    check(final_error < 0.001 * initial, "insufficient reconstruction improvement");
    check(final_error < 0.1 / condition, "error too large to resolve the weakest direction");
}

} // namespace

int main() {
    train(16, 8, 100);
    train(8, 16, 1000);
    train(8, 8, 500);
}
