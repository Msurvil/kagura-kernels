#include <fpverify/metrics.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace fpverify;
using Clock = std::chrono::steady_clock;
constexpr std::size_t samples = 9;

struct Workload {
    const char* name;
    std::size_t rows;
    std::size_t width;
    bool logits;
    int repetitions;
    Values p, q;

    double run(Backend backend) const {
        double result = 0;
        for (std::size_t i = 0; i < rows; ++i) {
            const auto a = p.subspan(i * width, width);
            const auto b = q.subspan(i * width, width);
            if (logits) {
                const auto l = logit_metrics(a, b, backend);
                result += l.kl + l.js + l.top5_overlap() + l.p.margin + l.q.margin
                          + static_cast<double>(l.p.indices[0] + l.q.indices[0]);
            } else {
                const auto v = vector_metrics(a, b, backend);
                result += v.cosine + v.rmse + v.max_abs;
            }
        }
        return result;
    }

    double time(Backend backend, double& checksum) const {
        double result = 0;
        const auto start = Clock::now();
        for (int i = 0; i < repetitions; ++i) result += run(backend);
        const auto stop = Clock::now();
        checksum += result;
        return std::chrono::duration<double>(stop - start).count() / repetitions;
    }

    void print(const char* backend, double seconds) const {
        const double gb = static_cast<double>(rows * width * 2 * sizeof(float)) / 1e9;
        std::cout << std::left << std::setw(34) << name << std::setw(8) << backend
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << seconds * 1e6 << " us  "
                  << std::setw(7) << gb / seconds << " GB/s";
    }

    void measure(double& checksum) const {
        const bool simd = avx2_available();
        const double reference = run(Backend::Scalar);
        if (simd && !(std::abs(reference - run(Backend::AVX2)) < 1e-5))
            throw std::runtime_error("benchmark preflight parity failed");
        std::array<double, samples> scalar{}, avx{};
        for (std::size_t i = 0; i < samples; ++i) {
            if (simd && i % 2) avx[i] = time(Backend::AVX2, checksum);
            scalar[i] = time(Backend::Scalar, checksum);
            if (simd && !(i % 2)) avx[i] = time(Backend::AVX2, checksum);
        }
        std::sort(scalar.begin(), scalar.end());
        const double baseline = scalar[samples / 2];
        print("Scalar", baseline);
        std::cout << '\n';
        if (simd) {
            std::sort(avx.begin(), avx.end());
            const double accelerated = avx[samples / 2];
            print("AVX2", accelerated);
            std::cout << "   speedup " << baseline / accelerated << "x\n";
        } else {
            std::cout << "AVX2 + FMA unavailable, speedup N/A\n";
        }
    }
};

} // namespace

int main() {
    try {
        std::vector<float> p(40 * 5120), q(p.size());
        std::mt19937 random(42);
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] = static_cast<float>(random() >> 8) * 0x1p-20f - 8.0f;
            q[i] = p[i] + static_cast<float>(random() >> 8) * 0x1p-26f - 0.125f;
        }
        std::cout << "Median of " << samples << " batches, time per workload, GB/s counts both inputs once\n";
        double checksum = 0;
        Workload{"vector_metrics 40 x 5120", 40, 5120, false, 32, p, q}.measure(checksum);
        Workload{"vector_metrics 131072", 1, 131072, false, 48, p, q}.measure(checksum);
        Workload{"logit_metrics 131072", 1, 131072, true, 4, p, q}.measure(checksum);
        std::cout << "Checksum " << std::setprecision(9) << checksum << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
