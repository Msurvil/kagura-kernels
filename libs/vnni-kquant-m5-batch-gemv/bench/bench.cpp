#include "../tests/data.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
using kquant::Backend;

template<class F>
double median_us(F call) {
    call();
    std::array<double, 7> times;
    for (auto& us : times) {
        unsigned n = 0;
        const auto start = Clock::now();
        Clock::duration elapsed;
        do {
            call();
            ++n;
            elapsed = Clock::now() - start;
        } while (elapsed < std::chrono::milliseconds(8));
        us = std::chrono::duration<double, std::micro>(elapsed).count() / n;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template<kquant::Weight W>
bool measure(const char* format) {
    constexpr std::size_t h = 5120, i = 2304;
    kquant::Engine engine;
    bool passed = true;
    for (auto m : {1u, 2u, 4u, 5u, 8u}) {
        sample::Data<W> d({i, h, m});
        std::vector<float> ref(i * m);
        kquant::float_reference<W, float>(d.shape, d.weights, d.input, ref);
        const double scalar = median_us([&] { d.run(engine, Backend::scalar); });
        const auto gold = d.result;
        for (auto b : {Backend::avx2, Backend::vnni}) {
            if (!kquant::available(b)) continue;
            const double vector = median_us([&] { d.run(engine, b); });
            const auto cosine = sample::cosine(d.result, ref);
            double error = 0;
            for (std::size_t k = 0; k < gold.size(); ++k) {
                const double delta = std::abs(double(gold[k]) - d.result[k]);
                if (!std::isfinite(delta)) throw std::runtime_error("Nonfinite dot");
                error = std::max(error, delta);
            }
            const double rate = double(h * i * m) / (vector * 1000);
            std::printf("%s %s %u %9.2f %8.2f %6.2f %6.2f %.9f %.8g\n",
                        format, b == Backend::vnni ? "VNNI" : "AVX2", m,
                        scalar, vector, scalar / vector, rate, cosine, error);
            std::fflush(stdout);
            passed &= cosine >= .999 && error <= 1e-4 && scalar / vector >= 3;
        }
    }
    return passed;
}
} // namespace

int main() {
    if (!kquant::available(Backend::avx2)) {
        std::puts("AVX2 unavailable, no SIMD benchmark");
        return 1;
    }
    std::puts("H=5120 I=2304 threads=1 seed=7321");
    std::puts("fmt isa  M scalar_us  simd_us  ratio  GMAC/s cosine      max_error");
    bool ok = measure<kquant::SB4>("SB4");
    ok &= measure<kquant::SB5>("SB5");
    ok &= measure<kquant::SB6>("SB6");
    return ok ? 0 : 1;
}
