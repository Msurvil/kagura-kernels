#include "dora/distill.hpp"
#include "dora/dora.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using Values = std::vector<double>;
using Clock = std::chrono::steady_clock;
using Backend = dora::Backend;

struct Generator {
    std::uint32_t state = 4137;
    Values generate(std::size_t size, double scale) {
        Values values(size);
        for (auto& value : values) {
            state = 1664525U * state + 1013904223U;
            value = scale * (static_cast<double>(state) * 0x1p-31 - 1.0);
        }
        return values;
    }
};

template<class F>
void benchmark(const char* name, int repetitions, F run) {
    constexpr std::size_t trials = 9;
    const bool vectorized = dora::avx2_available();
    std::array<double, trials> scalar{}, avx{};
    double checksum = 0;
    for (int i = 0; i < 3; ++i) {
        const double result = run(Backend::scalar);
        if (!std::isfinite(result) || (vectorized && result != run(Backend::avx2)))
            throw std::runtime_error("benchmark checksum mismatch");
    }
    const auto measure = [&](Backend backend) {
        const auto start = Clock::now();
        for (int i = 0; i < repetitions; ++i) checksum += run(backend);
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
        return elapsed.count() / repetitions;
    };
    for (std::size_t i = 0; i < trials; ++i) {
        if (vectorized && i % 2 == 1) avx[i] = measure(Backend::avx2);
        scalar[i] = measure(Backend::scalar);
        if (vectorized && i % 2 == 0) avx[i] = measure(Backend::avx2);
    }
    std::sort(scalar.begin(), scalar.end());
    std::sort(avx.begin(), avx.end());
    const double a = scalar[trials / 2], b = avx[trials / 2];
    std::printf("%s (%d steps/sample)\n", name, repetitions);
    std::printf("  scalar  %.6f ms/step  %.1f steps/s\n", a, 1000.0 / a);
    if (vectorized)
        std::printf("  AVX2    %.6f ms/step  %.1f steps/s  %.2fx speedup\n", b, 1000.0 / b, a / b);
    else
        std::puts("  AVX2/FMA unavailable");
    std::printf("  checksum %.10g\n", checksum);
}

void projection(Generator& gen) {
    constexpr std::size_t n = 512, o = 1024, r = 8;
    const auto base = gen.generate(n * o, 0.2);
    const auto b = gen.generate(n * r, 0.1);
    const auto a = gen.generate(r * o, 0.1);
    const auto m = gen.generate(o, 2);
    const auto x = gen.generate(n, 1);
    const auto dy = gen.generate(o, 1);
    const dora::Weights weights{n, o, r, 0.5, base, b, a, m};
    Values scratch(n), y(o), dm(o), da(r * o), db(n * r), dx(n);
    benchmark("DoRA forward + exact backward, 512 x 1024, rank 8", 6, [&](Backend backend) {
        dora::forward(weights, x, y, scratch, backend);
        dora::backward(weights, x, dy, {dm, da, db, dx}, scratch,
                       dora::NormGradient::exact, backend);
        return y[37] + dm[101] + da[121] + db[247] + dx[21];
    });
}

void distillation(Generator& gen) {
    constexpr std::size_t n = 32768;
    const auto logits = gen.generate(n, 4);
    Values d_logits(n);
    std::array<std::size_t, dora::top_k> ids{};
    std::array<double, dora::top_k> p{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = (613 * i + 17) % n;
        p[i] = 1.0 / (1.0 + i);
    }
    const double sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (auto& prob : p) prob *= 0.85 / sum;
    benchmark("Top-64 KL + JSD + gradient, vocabulary 32768", 64, [&](Backend backend) {
        auto loss = dora::distill({ids, p, 0.15}, logits, d_logits, {1.6, 1.0, 0.5}, backend);
        return loss.total + d_logits[17] + d_logits[126];
    });
}

} // namespace

int main() {
    std::puts("One thread, binary64, median of 9 samples after 3 warm-ups");
    Generator gen;
    projection(gen);
    distillation(gen);
}
