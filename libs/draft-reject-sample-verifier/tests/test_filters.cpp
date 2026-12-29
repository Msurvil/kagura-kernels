#include "test.hpp"

int main() {
    dr::Sampler sampler(4);
    dr::Distribution row(4);
    const auto p = row.probabilities();
    const std::array logits{std::log(4.0), 0.0, std::log(2.0), -test::infinity};
    sampler.filter(logits, row);
    CHECK(test::near(p[0], 4.0 / 7) && test::near(p[1], 1.0 / 7));
    CHECK(test::near(p[2], 2.0 / 7) && p[3] == 0.0);
    sampler.filter(logits, row, {0.5, 100, 1.0});
    CHECK(test::near(p[0], 16.0 / 21) && test::near(p[2], 4.0 / 21));
    sampler.filter(logits, row, {1, 2, 1});
    CHECK(test::near(p[0], 2.0 / 3) && p[1] == 0.0 && test::near(p[2], 1.0 / 3));
    // The first token alone clears 0.6 only after renormalizing the top two.
    sampler.filter(logits, row, {1, 2, 0.6});
    CHECK(p[0] == 1.0);
    sampler.filter(logits, row, {1, 0, 0.6});
    CHECK(test::near(p[0], 2.0 / 3) && p[1] == 0.0 && test::near(p[2], 1.0 / 3));

    const std::array tied{5.0, 5.0, 5.0, 5.0};
    sampler.filter(tied, row, {1, 0, 0.5});
    CHECK(p[0] == 0.5 && p[1] == 0.5 && p[2] == 0 && p[3] == 0);
    sampler.filter(tied, row, {1, 2});
    CHECK(p[0] == 0.5 && p[1] == 0.5 && p[2] == 0 && p[3] == 0);
    for (const auto options : {dr::Filter{0}, dr::Filter{1, 1}, dr::Filter{1, 0, 0}}) {
        sampler.filter(tied, row, options);
        CHECK(row.mode() == 0 && p[0] == 1.0 && p[1] == 0.0);
    }
    sampler.filter(logits, row, {test::tiny});
    CHECK(p[0] == 1.0 && p[1] == 0.0 && p[2] == 0.0 && p[3] == 0.0);
    sampler.filter(logits, row, {test::infinity});
    CHECK(p[0] == 1.0 / 3 && p[1] == p[0] && p[2] == p[0] && p[3] == 0.0);

    const std::array extreme{-test::huge, test::huge, -test::infinity, -test::infinity};
    sampler.filter(extreme, row, {test::huge});
    CHECK(test::near(p[0], 1.0 / (1 + std::exp(2.0))));
    CHECK(row.mode() == 1 && test::near(p[0] + p[1], 1.0));
    sampler.filter(p, row, {1, 2}); // Aliased logits.
    CHECK(p[1] > p[0] && test::near(p[0] + p[1], 1.0) && p[2] == 0 && p[3] == 0);
    row.assign_weights(std::array{test::huge, 0.0, test::huge, 0.0});
    CHECK(p[0] == 0.5 && p[2] == 0.5);
    row.assign_weights(std::array{0.0, test::tiny, 0.0, test::tiny});
    CHECK(p[1] == 0.5 && p[3] == 0.5);
}
