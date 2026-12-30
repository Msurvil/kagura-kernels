#include "support.hpp"

#include <limits>

namespace test {
using opt8bit::BFloat16;

constexpr float unit = 1.0f / 128;
static_assert(BFloat16(1 + unit / 2).bits == 0x3f80);
static_assert(BFloat16(1 + 1.5f * unit).bits == 0x3f82);
static_assert(BFloat16(-0.0f).bits == 0x8000);
static_assert(BFloat16::stochastic(-1 - unit / 2, 32767).bits == 0xbf80);
static_assert(BFloat16::stochastic(-1 - unit / 2, 32768).bits == 0xbf81);

void nearest(opt8bit::Algorithm algorithm) {
    constexpr std::size_t n = 259;
    opt8bit::Optimizer low(n, algorithm), full(n, algorithm);
    std::vector<BFloat16> w(n);
    std::vector<float> widened(n), g(n);
    test::fill(widened, 17);
    for (std::size_t i = 0; i < n; ++i) {
        w[i] = BFloat16(widened[i]);
    }
    for (int t = 0; t < 8; ++t) {
        test::fill(g, 733 + t);
        for (std::size_t i = 0; i < n; ++i) {
            widened[i] = static_cast<float>(w[i]);
        }
        low.step(w, g, 0.0625f);
        full.step(widened, g, 0.0625f);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(w[i] == BFloat16(widened[i]));
        }
        test::compare_state(low, full);
    }
}

void stochastic() {
    constexpr std::size_t n = 65537;
    std::vector<float> g(n, -1);
    std::vector<BFloat16> initial(n, BFloat16(1.0f));
    for (std::size_t i = 0; i < n; i += 2) {
        initial[i] = BFloat16(-1);
        g[i] = 1;
    }
    const auto sample = [&](std::uint64_t seed) {
        opt8bit::Optimizer opt(n, opt8bit::Algorithm::lion, {},
                               {.rounding = opt8bit::Rounding::stochastic, .seed = seed});
        auto w = initial;
        opt.step(w, g, unit / 4);
        std::array<int, 2> away{};
        for (std::size_t i = 0; i < n; ++i) {
            const auto value = static_cast<float>(w[i]);
            CHECK(value * g[i] < 0);
            CHECK(std::abs(value) == 1 || std::abs(value) == 1 + unit);
            away[i % 2] += w[i] != initial[i];
        }
        for (auto count : away) {
            CHECK(std::abs(2.0 * count / n - 0.25) < 0.01);
        }
        return w;
    };
    const auto first = sample(321);
    CHECK(first == sample(321));
    CHECK(first != sample(321ull + (1ull << 32)));
}

} // namespace test

int main() {
    CHECK(std::isinf(static_cast<float>(opt8bit::BFloat16(std::numeric_limits<float>::infinity()))));
    CHECK(std::isnan(static_cast<float>(opt8bit::BFloat16(std::bit_cast<float>(0x7f800001u)))));
    for (auto algorithm : test::algorithms) {
        test::nearest(algorithm);
    }
    test::stochastic();
}
