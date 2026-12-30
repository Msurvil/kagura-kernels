#include "support.hpp"

int main() {
    using Decision = dpo::MarginDecision;
    const dpo::MarginFilter filter({0.25, 2.0}, {1.0});
    const std::array rows{
        test::row(0, 0), test::row(1, 0.25), test::row(2, std::nextafter(0.25, 0.0)),
        test::row(3, std::nextafter(-2.0, -3.0)), test::row(4, -2.0), test::row(5, 8.0),
        test::row(6, -0.125)};
    CHECK(filter.classify(rows[1]) == Decision::Keep);
    CHECK(filter.classify(rows[2]) == Decision::LowMargin);
    CHECK(filter.classify(rows[3]) == Decision::SuspectedFlip);
    CHECK(filter.classify(rows[4]) == Decision::LowMargin);
    auto separate = rows;
    const auto counts = filter.apply(rows, separate);
    CHECK(counts.kept == 2 && counts.low_margin == 4 && counts.suspected_flips == 1);
    CHECK(separate[0] == rows[1] && separate[1] == rows[5] && separate[2] == rows[2]);
    auto compact = rows;
    CHECK(filter.apply(compact, compact).kept == 2 && compact == separate);

    const dpo::MarginFilter adjusted({0.25, 2.0}, {1.0, 0.5});
    CHECK(adjusted.classify(rows[1]) == Decision::LowMargin);
    CHECK(adjusted.classify(test::row(1, 0, 10, 11)) == Decision::Keep);
    CHECK(adjusted.classify(test::row(1, 1, 20, 10)) == Decision::SuspectedFlip);
    const dpo::MarginFilter zero({0, 0}, {1.0});
    CHECK(zero.classify(rows[0]) == Decision::Keep);
    CHECK(zero.classify(rows[6]) == Decision::SuspectedFlip);
    CHECK(filter.apply({}, {}).kept == 0);
}
