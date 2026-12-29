#include "support.hpp"

#include <bit>

using namespace test;

namespace {

// The first d columns of each normalized Hadamard matrix are orthonormal.
// This constructs U diag(sigma) V^T without needing an SVD implementation.
std::vector<double> synthesize(size_t rows, size_t cols, const std::vector<double>& sigma) {
    std::vector<double> x(rows * cols);
    const double scale = 1.0 / std::sqrt(static_cast<double>(rows * cols));
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            for (size_t k = 0; k < sigma.size(); ++k) {
                const bool negative = std::popcount((i ^ j) & k) % 2 != 0;
                x[i * cols + j] += (negative ? -sigma[k] : sigma[k]) * scale;
            }
        }
    }
    return x;
}

double defect(muon::Workspace& workspace, const Buffer& x) {
    const auto d = std::min(workspace.rows(), workspace.cols());
    Buffer g(d * d);
    workspace.gram(x, g);
    for (size_t i = 0; i < d; ++i) {
        g[i * d + i] -= 1;
    }
    return norm(g);
}

void spectrum(size_t rows, size_t cols, double condition, muon::Backend backend) {
    muon::Workspace work(rows, cols, backend);
    std::vector<double> sigma(std::min(rows, cols));
    for (size_t i = 0; i < sigma.size(); ++i) {
        sigma[i] = std::pow(condition, -static_cast<double>(i) / (sigma.size() - 1));
    }
    const auto original = synthesize(rows, cols, sigma);
    const Buffer input(original.begin(), original.end());
    constexpr float eps = 1.0e-7f;
    const double divisor = norm(input) + eps;
    Buffer normalized = input;
    for (float& value : normalized) {
        value = static_cast<float>(value / divisor);
    }
    Buffer output(input.size());
    work.orthogonalize(input, output, eps);
    const double before = defect(work, normalized);
    const double after = defect(work, output);
    check(after < before * (condition < 2 ? 0.08 : 0.4), "insufficient Gram error decrease");

    for (double& z : sigma) {
        z /= divisor;
        for (int step = 0; step < 5; ++step) {
            z *= 3.4445 + z * z * (-4.7750 + 2.0315 * z * z);
        }
    }
    // The Frobenius distance bounds the perturbation of every singular value.
    const double residual = test::distance(output, synthesize(rows, cols, sigma));
    const double peak = *std::max_element(sigma.begin(), sigma.end());
    check(residual < 2.0e-4, "incorrect transformation of the singular spectrum");
    check(peak + residual < 1.21 && peak - residual > 0.98, "spectral norm out of bounds");
    check(*std::min_element(sigma.begin(), sigma.end()) - residual > 0.67,
          "a nonzero singular direction was lost");
    if (backend == muon::Backend::automatic) {
        std::cout << rows << 'x' << cols << " condition " << condition
                  << " Gram error " << before << " -> " << after
                  << " spectral upper bound " << peak + residual << '\n';
    }
}

} // namespace

int main() {
    for (auto backend : backends) {
        for (double condition : {1.1, 100.0}) {
            spectrum(32, 32, condition, backend);
            spectrum(64, 32, condition, backend);
            spectrum(32, 64, condition, backend);
        }
        muon::Workspace work(3, 2, backend);
        Buffer x{3, 0, 4, 0, 0, 0};
        work.orthogonalize(x, x);
        check(norm(x) > 0.68 && norm(x) < 0.71, "rank-one singular value");
        check(x[1] == 0 && x[3] == 0 && x[4] == 0 && x[5] == 0, "lost exact null space");
        x.assign(6, 0.0f);
        work.orthogonalize(x, x);
        check(norm(x) == 0, "zero matrix must stay zero");
    }
}
