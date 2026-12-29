#include "test_support.hpp"

int main() {
    dm::TransitionCounter counter({.vocabulary_size = 7, .bigram_capacity = 8,
        .trigram_capacity = 8, .rank = 3, .half_life = 0, .prior_mass = 2, .backoff_mass = 3});
    const auto initial = counter.lookup();
    CHECK(!initial.bigram_hit() && !initial.trigram_hit() && initial.entries().empty());
    test::near(initial.log_probability(0), -std::log(7.0), 1e-14);
    CHECK(initial.log_probability(7) == -std::numeric_limits<double>::infinity());

    test::feed(counter, {1, 2, 3});
    test::feed(counter, {1, 2, 3});
    test::feed(counter, {0, 2, 4});
    test::feed(counter, {1, 2});
    const auto bias = counter.lookup();
    CHECK(counter.context().older == 1 && counter.context().last == 2);
    CHECK(bias.bigram_hit() && bias.trigram_hit());
    CHECK(bias.entries().size() == 2);
    CHECK(bias.entries()[0].token == 3 && bias.entries()[1].token == 4);
    const auto fallback = counter.lookup({6, 2});
    CHECK(fallback.bigram_hit() && !fallback.trigram_hit());
    double total = 0.0;
    for (dm::Token token = 0; token < 7; ++token) {
        const double c2 = token == 3 ? 2.0 : (token == 4 ? 1.0 : 0.0);
        const double c3 = token == 3 ? 2.0 : 0.0;
        const double p2 = (c2 + 2.0 / 7.0) / 5.0;
        const double p3 = (c3 + 3 * p2) / 5.0;
        test::near(std::exp(fallback.log_probability(token)), p2, 1e-14);
        test::near(std::exp(bias.log_probability(token)), p3, 1e-14);
        total += std::exp(bias.log_probability(token));
    }
    test::near(total, 1.0, 1e-14);
    counter.reset_context();
    CHECK(counter.lookup().entries().empty());
    CHECK(counter.accept(2));
    CHECK(counter.lookup().bigram_hit() && !counter.lookup().trigram_hit());

    // Both row supports can be full and disjoint after bigram eviction.
    dm::TransitionCounter split({.vocabulary_size = 40, .bigram_capacity = 1,
        .trigram_capacity = 1, .rank = dm::max_rank, .half_life = 0});
    for (dm::Token i = 0; i < dm::max_rank; ++i) {
        test::feed(split, {38, 39, i});
    }
    test::feed(split, {37, 1});
    for (dm::Token i = 16; i < 32; ++i) {
        test::feed(split, {39, i});
    }
    const auto combined = split.lookup({38, 39});
    CHECK(combined.entries().size() == 2 * dm::max_rank);
    total = 0;
    for (dm::Token i = 0; i < 40; ++i) {
        total += std::exp(combined.log_probability(i));
        CHECK((combined.delta(i) > 0) == (i < 32));
    }
    test::near(total, 1.0, 1e-14);
}
