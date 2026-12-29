#include <muon/muon.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using std::size_t;
using Buffer = std::vector<float>;

constexpr int warmups = 2;
constexpr int samples = 9;

Buffer make_input(size_t count, std::uint32_t seed) {
    Buffer result(count);
    for (float& x : result) {
        seed = seed * 1664525u + 1013904223u;
        x = static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
    }
    return result;
}

template<class Operation>
double median_ms(Operation operation) {
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i < warmups; ++i) {
        operation();
    }
    std::array<double, samples> times{};
    for (double& elapsed : times) {
        const auto start = Clock::now();
        operation();
        const auto stop = Clock::now();
        elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

double energy(const Buffer& data) {
    double result = 0;
    for (double value : data) {
        result += value * value;
    }
    if (!std::isfinite(result) || result == 0) {
        throw std::runtime_error("invalid benchmark result");
    }
    return result;
}

void measure(size_t rows, size_t cols) {
    muon::Workspace workspace(rows, cols);
    const auto gradient = make_input(rows * cols, 0x3573ab19u);
    auto weights = make_input(rows * cols, 0x89abcd31u);
    Buffer velocity(rows * cols), projected(rows * cols);
    const muon::Options options{0.02f, 0.95f, 0.01f, 1.0e-7f};
    const double ns = median_ms([&] { workspace.orthogonalize(gradient, projected); });
    const double step = median_ms([&] { workspace.step(weights, gradient, velocity, options); });

    // Useful matrix operations only. Count a multiply-add as two FLOPs and
    // each symmetric product once per lower-triangle entry, including diagonal.
    const double d = static_cast<double>(std::min(rows, cols));
    const double w = static_cast<double>(std::max(rows, cols));
    const double mflop = 5.0 * (d * (d + 1) * (w + d) + 2 * d * d * w) / 1.0e6;
    const auto checksum = energy(projected) + energy(weights) + energy(velocity);
    std::cout << rows << 'x' << cols << '\t' << std::fixed << std::setprecision(3)
              << ns << '\t' << mflop / ns << '\t' << step << '\t' << mflop / step
              << '\t' << checksum << '\n';
}

} // namespace

int main() {
    std::cout << "Single thread, " << (muon::avx2_available() ? "AVX2/FMA" : "scalar")
              << ", " << warmups << " warmups, median of " << samples << " calls\n"
              << "shape\tNS ms\tGFLOP/s\tstep ms\tGFLOP/s\tchecksum\n";
    measure(256, 256);
    measure(512, 512);
    measure(1024, 512);
}
