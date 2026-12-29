#include "test.hpp"

#include <cmath>
#include <stdexcept>

int main() {
    prefill::Selector index(3, 3, 60);
    const std::array a{3.f, -4.f, -1.f};
    const std::array b{-5.f, 1.f, 2.f};
    const std::array c{1.f, -2.f, 1.f};
    for (std::size_t block = 0; block < 20; ++block) {
        index.append(a);
        index.append(b);
        CHECK(index.token_count() == block * 3 + 2);
        CHECK(index.block_count() == block);
        CHECK(test::throws<std::out_of_range>([&] { (void)index.summary(block); }));
        index.append(c);
        auto s = index.summary(block);
        CHECK((s.k_min == std::vector<float>{-5, -4, -1}));
        CHECK((s.k_max == std::vector<float>{3, 1, 2}));
        CHECK((s.k_mean == std::vector<float>{-1.f / 3, -5.f / 3, 2.f / 3}));
        CHECK(s.max_norm == std::sqrt(30.0));
    }
    const auto copy = index.summary(0);
    index.clear();
    CHECK(index.block_count() == 0);
    index.append(b);
    index.clear();
    for (int i = 0; i < 3; ++i) {
        index.append(a);
    }
    const auto after = index.summary(0);
    CHECK(std::ranges::equal(after.k_mean, a));
    CHECK(after.k_min == after.k_max);
    CHECK(after.max_norm == std::sqrt(26.0));
    CHECK(copy.k_min[0] == -5);
}
