#include "test.hpp"

#include <limits>
#include <stdexcept>

int main() {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(test::throws<std::invalid_argument>([] { prefill::Selector index(0, 1, 3); }));
    CHECK(test::throws<std::invalid_argument>([] { prefill::Selector index(1, 0, 3); }));
    CHECK(test::throws<std::length_error>([&] { prefill::Selector index(128, 1, limit); }));

    const std::array key{1.f, 2.f};
    prefill::Selector empty(2, 8, 0);
    CHECK(empty.select_blocks(limit, key, limit, limit, limit).empty());
    CHECK(test::throws<std::length_error>([&] { empty.append(key); }));

    prefill::Selector index(2, 2, 7);
    index.append(key);
    CHECK(index.select_blocks(2, key, 1, 1, 1).empty());
    CHECK(test::throws<std::invalid_argument>([&] { index.append(std::array{1.f}); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)index.select_blocks(0, {}, 0, 0, 0); }));
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
        const std::array bad{-50.f, invalid};
        CHECK(test::throws<std::invalid_argument>([&] { index.append(bad); }));
        CHECK(test::throws<std::invalid_argument>([&] {
            (void)index.select_blocks(0, bad, 0, 0, 0);
        }));
    }
    CHECK(index.token_count() == 1);
    for (int i = 0; i < 6; ++i) {
        index.append(key);
    }
    CHECK(std::ranges::equal(index.summary(0).k_mean, key));
    CHECK(test::throws<std::length_error>([&] { index.append(key); }));
    CHECK(test::throws<std::out_of_range>([&] { (void)index.summary(3); }));
    CHECK(test::matches(index.select_blocks(1, key, limit, limit, limit), {}));
    CHECK(test::matches(index.select_blocks(2, key, limit, limit, limit), {0}));
    CHECK(test::matches(index.select_blocks(5, key, limit, 0, 0), {0, 1}));
    CHECK(test::matches(index.select_blocks(limit, key, limit, limit, limit), {0, 1, 2}));
    CHECK(test::matches(index.select_blocks(limit, key, limit, 1, 1), {0, 1, 2}));
    std::array<float, 2> short_scores{};
    std::array<double, 3> scores{};
    CHECK(test::throws<std::invalid_argument>([&] { index.score_blocks(key, short_scores); }));
    CHECK(test::throws<std::invalid_argument>([&] { index.score_blocks({}, scores); }));
    std::array<float, 5> storage{1.f, 2.f};
    const auto query = std::span(storage).first(2);
    CHECK(test::throws<std::invalid_argument>([&] {
        index.score_blocks(query, std::span(storage).subspan(1));
    }));
    index.score_blocks(query, std::span(storage).subspan(2));
    CHECK(storage[4] == 5.f);
    if (!prefill::avx2_available()) {
        CHECK(test::throws<std::invalid_argument>([&] {
            index.score_blocks(key, scores, prefill::Score::upper, prefill::Backend::avx2);
        }));
    }
}
