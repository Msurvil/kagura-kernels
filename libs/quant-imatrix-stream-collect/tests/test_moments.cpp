#include "test.hpp"

int main() {
    constexpr float values[] = {
        -3, 7, -1, 0, 10,
         0, 7, -5, 0, -2,
         3, 7,  0, 0,  1,
         4, 7,  2, 0, -1
    };
    constexpr double sums[] = {34, 196, 30, 0, 106};
    constexpr double means[] = {1, 7, -1, 0, 2};
    constexpr double peaks[] = {4, 7, 5, 0, 10};
    constexpr double m2[] = {30, 0, 26, 0, 90};
    for (auto backend : test::backends()) {
        for (auto mode : {imatrix::Summation::fp64, imatrix::Summation::exact}) {
            for (unsigned flags = 0; flags < 4; ++flags) {
                imatrix::Tensor t(5, {mode, bool(flags & 1), bool(flags & 2)});
                t.add(std::span(values).first(5), backend);
                t.add(std::span(values).subspan(5), backend);
                CHECK(t.n_tokens() == 4);
                CHECK(test::same(t.sum_sq(), sums));
                CHECK(t.m2().size() == ((flags & 1) ? 5u : 0u));
                CHECK(t.mean().size() == t.m2().size());
                if (flags & 2) CHECK(test::same(t.max_abs(), peaks));
                else CHECK(t.max_abs().empty());
                for (unsigned j = 0; j < 5; ++j) {
                    CHECK(t.importance(j) == sums[j] / 4);
                    if (flags & 1) {
                        CHECK(test::close(t.mean()[j], means[j]));
                        CHECK(test::close(t.m2()[j], m2[j]));
                        CHECK(test::close(t.variance(j), m2[j] / 4));
                    }
                }
            }
        }
    }
    constexpr std::uint16_t bf[] = {0x3f80, 0xc000, 0x4040, 0x4080};
    static_assert(imatrix::from_bf16(bf[0]) == 1.0f);
    imatrix::Tensor mixed(2, {imatrix::Summation::exact, true, true});
    mixed.add_bf16(bf);
    constexpr float extra[] = {-1, 1};
    mixed.add(extra);
    CHECK(mixed.n_tokens() == 3);
    CHECK(mixed.sum_sq()[0] == 11 && mixed.sum_sq()[1] == 21);
    CHECK(mixed.mean()[0] == 1 && mixed.mean()[1] == 1);
    CHECK(mixed.max_abs()[0] == 3 && mixed.max_abs()[1] == 4);
}
