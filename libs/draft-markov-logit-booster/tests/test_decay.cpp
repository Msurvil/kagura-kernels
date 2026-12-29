#include "test_support.hpp"

int main() {
    dm::TransitionCounter counter({.vocabulary_size = 5, .bigram_capacity = 4,
        .trigram_capacity = 4, .rank = 2, .half_life = 2, .prior_mass = 1});
    test::feed(counter, {0, 1});
    const auto first = counter.lookup({dm::no_token, 0});
    test::near(first.delta(1), std::log1p(5.0), 1e-14);
    test::feed(counter, {3, 4});
    const auto aged = counter.lookup({dm::no_token, 0});
    test::near(aged.delta(1), std::log1p(2.5), 1e-14);
    CHECK(!counter.accept(5));
    test::near(counter.lookup({dm::no_token, 0}).delta(1), aged.delta(1), 0);
    test::feed(counter, {0, 2});
    auto bias = counter.lookup({dm::no_token, 0});
    CHECK(bias.entries().front().token == 2);
    test::near(bias.delta(1), std::log1p(5.0 / 4), 1e-14);
    test::near(bias.delta(2), std::log1p(5.0), 1e-14);
    test::feed(counter, {0, 3});
    bias = counter.lookup({dm::no_token, 0});
    CHECK(bias.entries().size() == 2 && bias.delta(1) == 0.0);
    test::near(bias.delta(2), std::log1p(5.0 * 0.375), 1e-14);
    test::near(bias.delta(3), std::log1p(5.0 * 0.875), 1e-14);
    for (int i = 0; i < 2500; ++i) {
        CHECK(counter.accept(4));
    }
    CHECK(!counter.lookup({dm::no_token, 0}).bigram_hit());

    // A one-off successor cannot inherit a frequent token's count.
    dm::TransitionCounter heavy({.vocabulary_size = 5, .bigram_capacity = 1,
        .trigram_capacity = 0, .rank = 1, .half_life = 0});
    for (int i = 0; i < 20; ++i) {
        test::feed(heavy, {0, 1});
    }
    test::feed(heavy, {0, 2});
    CHECK(heavy.lookup({dm::no_token, 0}).entries().front().token == 1);
    for (int i = 0; i < 20; ++i) {
        test::feed(heavy, {0, 2});
    }
    CHECK(heavy.lookup({dm::no_token, 0}).entries().front().token == 2);
}
