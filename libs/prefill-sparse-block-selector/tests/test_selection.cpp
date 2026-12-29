#include "test.hpp"

int main() {
    prefill::Selector index(1, 2, 16);
    for (float x : {100.f, 3.f, 7.f, 7.f, 6.f, -1.f, 80.f, 90.f}) {
        index.append(std::array{x});
        index.append(std::array{x});
    }
    const std::array q{1.f};
    const std::array negative{-1.f};
    const std::array zero{0.f};
    CHECK(test::matches(index.select_blocks(16, q, 2, 1, 2), {0, 2, 3, 6, 7}));
    CHECK(test::matches(index.select_blocks(16, q, 1, 1, 2), {0, 2, 6, 7}));
    CHECK(test::matches(index.select_blocks(16, negative, 1, 1, 2), {0, 5, 6, 7}));
    CHECK(test::matches(index.select_blocks(16, q, 0, 2, 2), {0, 1, 6, 7}));
    CHECK(test::matches(index.select_blocks(16, q, 3, 0, 0), {0, 6, 7}));
    CHECK(test::matches(index.select_blocks(16, zero, 2, 2, 1), {0, 1, 2, 3, 7}));
    CHECK(test::matches(index.select_blocks(8, q, 0, 3, 3), {0, 1, 2, 3}));
    CHECK(test::matches(index.select_blocks(8, q, 0, 0, 0), {}));

    prefill::Selector contrast(2, 2, 4);
    contrast.append(std::array{10.f, 0.f});
    contrast.append(std::array{0.f, 10.f});
    contrast.append(std::array{6.f, 6.f});
    contrast.append(std::array{6.f, 6.f});
    const std::array both{1.f, 1.f};
    CHECK(test::matches(contrast.select_blocks(4, both, 1, 0, 0, prefill::Score::upper), {0}));
    CHECK(test::matches(contrast.select_blocks(4, both, 1, 0, 0, prefill::Score::centroid), {1}));
}
