#include "ortho/ortho.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace ortho;
using Clock = std::chrono::steady_clock;

constexpr std::size_t h = 5120, rows = 2304, ranks = 8;
constexpr double logical_bytes = 2.0 * rows * h * sizeof(double);

struct Timing {
    double ms;
    double ratio;
};

Timing measure(const Matrix& weights, const Matrix& basis, Backend backend) {
    std::array<double, 3> times{};
    const auto run = [&] {
        const auto start = Clock::now();
        const auto result = project(weights, basis, Side::Right, backend);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!(result.metrics.residual_alignment < 1e-6 && result.metrics.preserved_energy_ratio <= 1 &&
              result.metrics.preserved_energy_ratio > 0)) {
            throw std::runtime_error("benchmark projection invariant failed");
        }
        return Timing{ms, result.metrics.preserved_energy_ratio};
    };
    const auto warmup = run();
    for (double& ms : times) ms = run().ms;
    std::sort(times.begin(), times.end());
    return {times[1], warmup.ratio};
}

void display(Timing t) {
    std::cout << std::setw(12) << t.ms << std::setw(12) << logical_bytes / (t.ms * 1e6);
}
} // namespace

int main() {
    try {
        std::mt19937_64 generator(301);
        std::uniform_real_distribution<double> sample(-1, 1);
        Matrix w(rows, h), directions(h, ranks);
        for (double& value : w.data()) value = sample(generator);
        for (double& value : directions.data()) value = sample(generator);
        std::cout << "Right projection H=" << h << " I=" << rows << " (median of 3, logical read+write)\n"
                  << " k   Scalar ms        GB/s     AVX2 ms        GB/s     energy\n";
        for (std::size_t k = 1; k <= ranks; ++k) {
            Matrix candidates(h, k);
            for (std::size_t i = 0; i < h; ++i) {
                std::copy_n(directions.row(i).begin(), k, candidates.row(i).begin());
            }
            const Matrix basis = orthonormalize(candidates);
            const auto scalar = measure(w, basis, Backend::Scalar);
            std::cout << std::fixed << std::setprecision(3) << std::setw(2) << k;
            display(scalar);
            if (avx2_available()) {
                const auto avx2 = measure(w, basis, Backend::AVX2);
                if (std::abs(avx2.ratio - scalar.ratio) > 1e-11) {
                    throw std::runtime_error("backend energy mismatch");
                }
                display(avx2);
            } else {
                std::cout << std::setw(24) << "unavailable";
            }
            std::cout << std::setprecision(7) << std::setw(12) << scalar.ratio << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
