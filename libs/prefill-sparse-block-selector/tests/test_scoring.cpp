#include "test.hpp"

#include <cfenv>
#include <cmath>

namespace test {

template<class T>
void verify() {
    constexpr std::size_t dimensions = 37;
    constexpr std::size_t blocks = 35;
    constexpr std::size_t size = 7;
    prefill::Selector index(dimensions, size, size * blocks);
    test::Random random;
    std::array<float, dimensions> q{}, key{};
    for (auto& v : q) {
        v = random.value() / 7.f;
    }
    q[1] = -0.f;
    for (std::size_t t = 0; t < size * blocks; ++t) {
        for (auto& v : key) {
            v = random.value() / 3.f;
        }
        index.append(key);
    }

    for (auto score : {prefill::Score::upper, prefill::Score::centroid}) {
        std::array<T, blocks> expected{};
        for (std::size_t i = 0; i < blocks; ++i) {
            const auto s = index.summary(i);
            CHECK(std::fesetround(score == prefill::Score::upper ? FE_UPWARD : FE_TONEAREST) == 0);
            for (std::size_t d = 0; d < dimensions; ++d) {
                const double left = static_cast<double>(q[d]) * s.k_min[d];
                const double right = static_cast<double>(q[d]) * s.k_max[d];
                const float endpoint = left > right ? s.k_min[d] : s.k_max[d];
                const float v = score == prefill::Score::upper ? endpoint : s.k_mean[d];
                expected[i] = std::fma(static_cast<T>(q[d]), static_cast<T>(v), expected[i]);
            }
            CHECK(std::fesetround(FE_TONEAREST) == 0);
        }
        for (auto backend : test::backends()) {
            std::array<T, blocks + 2> out{};
            out.fill(T{-99});
            CHECK(std::fesetround(FE_DOWNWARD) == 0);
            index.score_blocks(q, std::span(out).subspan(1), score, backend);
            CHECK(std::fegetround() == FE_DOWNWARD);
            CHECK(std::fesetround(FE_TONEAREST) == 0);
            CHECK(out.front() == -99 && out.back() == -99);
            CHECK(std::ranges::equal(std::span(out).subspan(1, blocks), expected));
        }
    }
}

} // namespace test

int main() {
    test::verify<float>();
    test::verify<double>();
}
