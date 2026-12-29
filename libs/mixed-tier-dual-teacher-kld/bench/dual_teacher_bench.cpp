#include <mixed_kld/divergence.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

namespace {

using namespace mixed_kld;
constexpr std::size_t vocab = 131072;
constexpr int rounds = 9, iterations = 24;

struct Input {
    std::vector<float> fp, mid, candidate;
    std::size_t target;

    explicit Input(std::mt19937& random) : fp(vocab), mid(vocab), candidate(vocab) {
        auto noise = [&] { return static_cast<float>(random() >> 8) * 0x1p-23f - 1.0f; };
        double mass = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            const float x = noise();
            const float y = noise();
            fp[i] = 2.5f * (x + y + noise());
            mid[i] = std::round(fp[i] * 16) / 16;
            candidate[i] = std::round((fp[i] + 0.25f * noise()) * 4) / 4;
            mass += std::exp(static_cast<double>(fp[i]));
        }
        double draw = mass * static_cast<double>(random()) * 0x1p-32;
        target = 0;
        while (target + 1 < vocab && (draw -= std::exp(static_cast<double>(fp[target]))) > 0) {
            ++target;
        }
    }
};

struct Measurement {
    Evaluator evaluator;
    std::array<double, rounds> times{};
    double checksum = 0;

    explicit Measurement(Backend backend) : evaluator(vocab, backend) {}

    void measure(const std::array<Input, 4>& data, int round) {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        double sum = 0;
        for (int i = 0; i < iterations; ++i) {
            const auto& in = data[i % data.size()];
            const auto x = evaluator.evaluate(in.fp, in.mid, in.candidate, in.target);
            sum += x.fp.forward_kl + x.mid.reverse_kl + x.fp.jsd + x.retention_gap;
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - begin);
        times[round] = elapsed.count() / iterations;
        checksum += sum;
    }

    double print(const char* name) {
        std::sort(times.begin(), times.end());
        const double ms = times[rounds / 2];
        const double rate = vocab / (1000 * ms);
        std::cout << name << "  " << ms << " ms/sample  " << rate << " Mlogits/s per row  "
                  << 3 * rate << " Mlogits/s total  checksum " << checksum << '\n';
        return ms;
    }
};

} // namespace

int main() {
    std::mt19937 rng(2026);
    const std::array<Input, 4> data{Input(rng), Input(rng), Input(rng), Input(rng)};
    std::cout << std::fixed << std::setprecision(3)
              << "V=" << vocab << "  rounds=" << rounds << "  samples/round=" << iterations << '\n';
    Measurement scalar(Backend::scalar);
    scalar.measure(data, 0); // warm up, overwritten by the first timed round
    if (!avx2_available()) {
        for (int i = 0; i < rounds; ++i) scalar.measure(data, i);
        scalar.print("Scalar");
        std::cout << "AVX2/FMA unavailable, speedup unmeasured\n";
        return 0;
    }
    Measurement simd(Backend::avx2);
    simd.measure(data, 0);
    for (int i = 0; i < rounds; ++i) {
        (i % 2 ? scalar : simd).measure(data, i);
        (i % 2 ? simd : scalar).measure(data, i);
    }
    const double reference = scalar.print("Scalar");
    const double optimized = simd.print("AVX2/FMA");
    std::cout << "Speedup " << reference / optimized << "x\n";
    return std::abs(scalar.checksum - simd.checksum) <= 1e-6 ? 0 : 1;
}
