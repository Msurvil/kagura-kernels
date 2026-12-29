#include "check.hpp"

#include <limits>

using namespace adamw8;

static_assert(BFloat16::from_float(1.0f).bits == 0x3f80);
static_assert(BFloat16::from_float(-1.0f).value() == -1.0f);
static_assert(BFloat16::from_float(1.0f + 1.0f / 256).bits == 0x3f80);
static_assert(BFloat16::from_float(1.0f + 3.0f / 256).bits == 0x3f82);

int main() {
    check(std::isnan(BFloat16::from_float(std::numeric_limits<float>::quiet_NaN()).value()));
    check(std::isinf(BFloat16::from_float(-std::numeric_limits<float>::infinity()).value()));
    constexpr std::size_t n = 32781;
    std::vector<BFloat16> a(n, BFloat16::from_float(1)), b = a, c = a, d = a;
    std::vector<float> g(n, -1);
    Config cfg;
    cfg.adam = {1.0f / 256, 0, 0, 1, 0, 0};
    AdamW8 nearest(n, cfg);
    cfg.rounding = Rounding::stochastic;
    cfg.seed = 1345;
    AdamW8 serial(n, cfg);
    cfg.threads = 4;
    AdamW8 parallel(n, cfg);
    ++cfg.seed;
    AdamW8 changed(n, cfg);
    nearest.step(a, g);
    serial.step(b, g);
    parallel.step(c, g);
    changed.step(d, g);
    std::size_t up = 0, different = 0;
    for (std::size_t i = 0; i < n; ++i) {
        check(a[i].value() == 1);
        check(b[i].bits == c[i].bits);
        check(b[i].bits == 0x3f80 || b[i].bits == 0x3f81);
        up += b[i].bits == 0x3f81;
        different += b[i].bits != d[i].bits;
    }
    // The exact update is one quarter of a BF16 spacing above 1.
    check(std::abs(double(up) / n - 0.25) < 0.01 && different > n / 4);
    for (int t = 0; t < 7; ++t) {
        serial.step(b, g);
        parallel.step(c, g);
    }
    double mean = 0;
    for (std::size_t i = 0; i < n; ++i) {
        check(b[i].bits == c[i].bits);
        mean += b[i].value();
    }
    check(std::abs(mean / n - 1.015625) < 0.00025);
}
