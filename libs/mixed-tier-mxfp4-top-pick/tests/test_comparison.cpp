#include "check.hpp"

using namespace mxfp4;

int main() {
    const Candidate items[]{
        {3, 10, .25, 10, gib}, {2, 0, .75, 2, gib}, {6, 3, .5, 7, gib},
        {1, 4, .5, 2, gib / 4}
    };
    UpgradeSelector s(items);
    const auto rows = s.compare(gib);
    CHECK(rows[0].kl_reduction == 1.5);
    CHECK(rows[1].kl_reduction == 2.5);
    CHECK(rows[2].kl_reduction == 1 && rows[2].kl_per_gib == 4);
    CHECK(rows[3].kl_reduction == 3.5);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        CHECK(row.strategy == strategies[i]);
        const auto plan = s.select(row.strategy, gib);
        CHECK(plan.bytes == row.bytes && row.count == 1);
        CHECK(plan.kl_reduction == row.kl_reduction && plan.kl_per_gib() == row.kl_per_gib);
        CHECK(row.kl_reduction <= rows.back().kl_reduction);
    }
    for (const auto& row : s.compare(5 * gib)) {
        CHECK(row.bytes == 3 * gib + gib / 4 && row.count == 4);
        CHECK(test::near(row.kl_per_gib, 8.5 / 3.25));
    }
    for (const auto& row : s.compare(0)) {
        CHECK(row.kl_reduction == 0 && row.kl_per_gib == 0 && row.count == 0);
    }
}
