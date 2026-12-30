#include "support.hpp"

namespace test {

void strong_bias() {
    std::vector<dpo::PreferencePair> data;
    for (std::uint32_t i = 0; i < 5000; ++i) {
        const auto base = 20 + (i * 17) % 120;
        const auto longer = base + 10 + i % 30;
        for (int j = 0; j < 20; ++j) {
            const bool positive = j < 16;
            const bool win = j < 15 || j == 16;
            data.push_back(test::row(data.size(), 1, positive ? longer : base,
                                     positive ? base : longer, win ? 1.0 : -1.0));
        }
    }
    const auto before = dpo::bias_stats(data);
    CHECK(before.mean_length_diff > 14 && before.win_correlation.value() > 0.5);
    CHECK(before.preference_correlation.value() > 0.5);

    dpo::LengthDebiasFilter filter(data.size(), {47});
    auto selected = data;
    const auto count = filter.apply(data, selected);
    CHECK(count == 20000);
    selected.resize(count);
    const auto after = dpo::bias_stats(selected);
    CHECK(std::abs(after.mean_length_diff) < 1e-10);
    CHECK(std::abs(after.win_correlation.value()) < 0.05);
    CHECK(std::abs(after.preference_correlation.value()) < 1e-10);
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(selected[i] == data[selected[i].prompt_id]);
        CHECK(i == 0 || selected[i - 1].prompt_id < selected[i].prompt_id);
    }
    auto replay = data;
    CHECK(filter.apply(replay, replay) == count);
    CHECK(std::equal(selected.begin(), selected.end(), replay.begin()));
    dpo::LengthDebiasFilter changed(data.size(), {48});
    CHECK(changed.apply(data, replay) == count);
    CHECK(!std::equal(selected.begin(), selected.end(), replay.begin()));
}

} // namespace test

int main() {
    test::strong_bias();
    std::array rows{
        test::row(0, 1, 10, 10), test::row(1, 1, 0, 0),
        test::row(2, 1, 12, 10), test::row(3, 1, 10, 12, -1), // Different win.
        test::row(4, 1, 15, 10), test::row(5, 1, 100, 105),    // Different ratio.
        test::row(6, 1, 0, 7, 0), test::row(7, 1, 7, 0, 0)};
    dpo::LengthDebiasFilter filter(rows.size());
    CHECK(filter.apply(rows, rows) == 4);
    CHECK(rows[0].prompt_id == 0 && rows[1].prompt_id == 1);
    CHECK(rows[2].prompt_id == 6 && rows[3].prompt_id == 7);
    CHECK(filter.apply({}, {}) == 0);

    std::array near{test::row(0, 1, 100, 109), test::row(1, 1, 100, 117),
                    test::row(2, 1, 111, 100), test::row(3, 1, 113, 100)};
    CHECK(filter.apply(near, near) == 0);
    dpo::LengthDebiasFilter relaxed(near.size(), {1, 2});
    CHECK(relaxed.apply(near, near) == 2);
    CHECK(near[0].prompt_id == 0 && near[1].prompt_id == 2);
    std::array one_sided{test::row(0), test::row(1)};
    CHECK(filter.apply(one_sided, one_sided) == 0);
}
