#include "test.hpp"

#include <array>

using namespace parity;

int main() {
    SplitMix64 stream(0);
    CHECK(stream.next() == 0xe220a8397b1dcdafULL);
    CHECK(stream.next() == 0x6e789e6aa1b965f4ULL);
    constexpr std::size_t k = 512;
    std::array<float, k * 3> w{}, other{};
    std::array<float, k> x{}, y{};
    for (auto pattern : {Pattern::normal, Pattern::outliers, Pattern::alternating,
                         Pattern::subnormal, Pattern::cancellation, Pattern::power_law}) {
        generate(pattern, 42, w, x);
        generate(pattern, 42, other, y);
        CHECK(w == other && x == y);
        generate(pattern, 43, other, y);
        CHECK(w != other && x != y);
        std::array<double, 3> gold{};
        std::array<float, 3> result{};
        gold_gemv(w, x, gold);
        gemv(w, x, result);
        CHECK(evaluate(gold, result).finite_pairs == 3);
        for (std::size_t i = 0; i < k; ++i) {
            if (pattern == Pattern::subnormal) {
                CHECK(std::fpclassify(x[i]) == FP_SUBNORMAL);
                CHECK(std::fpclassify(w[i]) == FP_SUBNORMAL);
            } else if (pattern == Pattern::alternating) {
                CHECK(std::signbit(w[i]) == static_cast<bool>(i % 2));
                CHECK(x[i] >= 0);
            } else if (pattern == Pattern::cancellation && i % 4 == 0) {
                CHECK(w[i] == -w[i + 2] && x[i] == x[i + 2]);
            } else if (pattern == Pattern::power_law && i) {
                CHECK(std::abs(x[i]) < std::abs(x[i - 1]));
            }
        }
        if (pattern == Pattern::normal || pattern == Pattern::outliers) {
            double mean = 0, energy = 0, channels = 0;
            for (std::size_t i = 0; i < k; ++i) {
                mean += x[i];
                energy += x[i] * x[i];
                if (i % 64 == 0) channels += x[i] * x[i];
            }
            if (pattern == Pattern::normal) {
                CHECK(std::abs(mean / k) < .15 && energy / k > .7 && energy / k < 1.3);
            } else CHECK(channels > energy * .5);
        }
    }
    generate(Pattern::normal, 0, {}, {});
    CHECK(test::rejects([&] { generate(Pattern::normal, 0, w, {}); }));
    CHECK(test::rejects([&] { generate(Pattern::normal, 0, std::span{w}.first(5), x); }));
    CHECK(test::rejects([&] { generate(static_cast<Pattern>(123), 0, w, x); }));
}
