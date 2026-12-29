#include "test_support.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t elements = 512 * 512;
constexpr double target_sqnr = 35.0;
constexpr double target_cosine = 0.9999;

// Use a fixed transformation of integer samples so the sequence does not
// depend on the implementation of a standard distribution.
std::array<double, 2> normals(std::mt19937& rng) {
    const double u = (rng() + 0.5) * 0x1p-32;
    const double v = (rng() + 0.5) * 0x1p-32;
    const double r = std::sqrt(-2 * std::log(u));
    const double angle = 2 * std::numbers::pi * v;
    return {r * std::cos(angle), r * std::sin(angle)};
}

// Relax the block constraint completely. Each nonzero magnitude may
// choose any (8..15) * 2^k, including values from the subnormal range.
// Track the best squared error also after a global gain, for cosine.
struct PrecisionBound {
    static constexpr int steps = 64;
    std::array<double, steps + 1> error{};

    void add(double magnitude) {
        if (magnitude == 0) {
            return;
        }
        int exponent;
        std::frexp(magnitude, &exponent);
        const double unit = std::ldexp(1.0, exponent - 4);
        for (int i = 0; i <= steps; ++i) {
            const double gain = 1.0 + static_cast<double>(i) / steps;
            double step = gain * unit;
            if (magnitude < 8 * step) {
                step *= 0.5;
            }
            const double delta = magnitude - std::round(magnitude / step) * step;
            error[i] += delta * delta;
        }
    }

    double cosine_ceiling(double energy) const {
        // The least-squares gain for any positive cosine c has residual
        // norm sqrt(1-c^2) relative to the signal. Powers of two fold the
        // gain into [1,2]. Moving it to the nearest grid point increases
        // relative residual norm by at most half a grid step.
        const double best = *std::min_element(error.begin(), error.end());
        const double lower = std::max(0.0, std::sqrt(best / energy) - 0.5 / steps);
        return std::sqrt(1 - lower * lower);
    }
};

bool measure(bool heavy) {
    std::mt19937 rng(20261229u);
    std::vector<float> weights(elements), decoded(elements);
    std::vector<mxfp8::Block> blocks(elements / 32);
    for (auto& x : weights) {
        const auto [a, b] = ::normals(rng);
        const auto [c, d] = ::normals(rng);
        const double denominator = heavy ? std::sqrt((b * b + c * c + d * d) / 3) : 1;
        x = static_cast<float>(a / denominator);
    }
    CHECK(mxfp8::avx2::encode(weights, blocks));
    CHECK(mxfp8::avx2::decode(blocks, decoded));
    for (const auto& block : blocks) {
        // The lattice bound below assumes no saturation at the FP32 limit.
        CHECK(block.scale <= 246);
    }
    double energy = 0, output_energy = 0, product = 0, error = 0;
    PrecisionBound bound;
    for (std::size_t i = 0; i < elements; ++i) {
        const double x = weights[i];
        const double y = decoded[i];
        energy += x * x;
        output_energy += y * y;
        product += x * y;
        error += (x - y) * (x - y);
        bound.add(std::abs(x));
    }
    const double sqnr = 10 * std::log10(energy / error);
    const double cosine = product / std::sqrt(energy * output_energy);
    const double best_sqnr = 10 * std::log10(energy / bound.error[0]);
    const double best_cosine = bound.cosine_ceiling(energy);
    const bool meets = sqnr > target_sqnr && cosine >= target_cosine;
    std::printf("%-12s SQNR %.6f dB, cosine %.9f, upper bounds %.6f dB and %.9f, "
                "requested targets %s\n", heavy ? "Student-t(3)" : "Gaussian",
                sqnr, cosine, best_sqnr, best_cosine, meets ? "met" : "missed");

    // Check for regressions against the independent per-element optimum.
    CHECK(error >= bound.error[0] * (1 - 1e-10));
    CHECK(error <= bound.error[0] * 1.0001);
    CHECK(cosine <= best_cosine + 1e-10);
    CHECK(cosine >= std::sqrt(1 - bound.error[0] * 1.0001 / energy));
    return meets;
}
} // namespace

int main(int argc, char** argv) {
    const bool strict = argc == 2 && std::string_view(argv[1]) == "--require-targets";
    CHECK(argc == 1 || strict);
    const bool normal = ::measure(false);
    const bool heavy = ::measure(true);
    return strict && !(normal && heavy) ? EXIT_FAILURE : EXIT_SUCCESS;
}
