#include "support.hpp"

int main() {
    const auto empty = dpo::bias_stats({});
    CHECK(empty.count == 0 && empty.mean_length_diff == 0.0);
    CHECK(!empty.win_correlation && !empty.preference_correlation);

    std::array rows{test::row(1, 1, 13, 10), test::row(2, 1, 9, 10, -1),
                    test::row(3, 1, 10, 10, 0), test::row(4, 1, 12, 10)};
    CHECK(rows[1].win() == 0.0 && rows[2].win() == 0.5);
    const auto stats = dpo::bias_stats(rows);
    CHECK(stats.count == 4 && test::near(stats.mean_length_diff, 1.0));
    CHECK(test::near(stats.win_correlation.value(), 2.5 / std::sqrt(6.875)));
    CHECK(test::near(stats.preference_correlation.value(), 1.0 / std::sqrt(3.5)));

    for (auto& row : rows) {
        std::swap(row.chosen_len, row.rejected_len);
    }
    CHECK(test::near(dpo::bias_stats(rows).win_correlation.value(), -stats.win_correlation.value()));
    for (auto& row : rows) {
        row.chosen_score = 1.0;
    }
    const auto uniform_wins = dpo::bias_stats(rows);
    CHECK(!uniform_wins.win_correlation);
    CHECK(test::near(uniform_wins.preference_correlation.value(), -stats.preference_correlation.value()));
    rows[0].chosen_score = -1.0;
    for (auto& row : rows) {
        row.chosen_len = row.rejected_len;
    }
    const auto equal = dpo::bias_stats(rows);
    CHECK(!equal.win_correlation && !equal.preference_correlation);

    constexpr auto top = std::numeric_limits<std::uint32_t>::max();
    const std::array extreme{test::row(1, 1, top, 0), test::row(2, 1, top - 1, 0, -1)};
    CHECK(dpo::bias_stats(extreme).win_correlation.value() == 1.0);
}
