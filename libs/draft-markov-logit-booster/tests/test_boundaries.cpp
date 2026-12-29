#include "test_support.hpp"

#include <stdexcept>

namespace test {

template<class Exception, class Function>
void rejects(Function call) {
    try {
        call();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

} // namespace test

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    for (auto config : {dm::CounterConfig{0}, dm::CounterConfig{.vocabulary_size = 1, .rank = 0},
                        dm::CounterConfig{.vocabulary_size = 1, .rank = dm::max_rank + 1},
                        dm::CounterConfig{.vocabulary_size = 1, .half_life = -1},
                        dm::CounterConfig{.vocabulary_size = 1, .half_life = nan},
                        dm::CounterConfig{.vocabulary_size = 1, .prior_mass = 0},
                        dm::CounterConfig{.vocabulary_size = 1, .backoff_mass = inf}}) {
        test::rejects<std::invalid_argument>([&] { dm::TransitionCounter counter(config); });
    }
    test::rejects<std::length_error>([] {
        dm::TransitionCounter counter({.vocabulary_size = 10,
            .bigram_capacity = std::numeric_limits<std::size_t>::max()});
    });
    for (auto config : {dm::BoosterConfig{.beta = -1}, dm::BoosterConfig{.beta = 3},
                        dm::BoosterConfig{.learning_rate = -1}, dm::BoosterConfig{.beta = nan},
                        dm::BoosterConfig{.max_beta = inf}}) {
        test::rejects<std::invalid_argument>([&] { dm::LogitBooster booster(config); });
    }

    dm::TransitionCounter counter({.vocabulary_size = 10, .bigram_capacity = 3,
        .trigram_capacity = 3});
    test::feed(counter, {0, 9});
    CHECK(!counter.accept(dm::no_token) && !counter.accept(10));
    CHECK(counter.context().older == 0 && counter.context().last == 9);
    CHECK(counter.lookup({9, 10}).entries().empty());
    const auto bias = counter.lookup({dm::no_token, 0});
    for (auto backend : {dm::Backend::scalar, dm::Backend::automatic}) {
        dm::LogitBooster booster({.backend = backend});
        std::array<float, 10> input{}, output{};
        std::array<float, 2> subset{};
        const std::array<dm::Token, 2> bad_ids{0, 10};
        CHECK(!booster.boost({}, {}, bias));
        CHECK(!booster.boost(input, subset, bias));
        CHECK(!booster.boost(subset, subset, bias));
        CHECK(!booster.boost(subset, subset, bias, nullptr, bad_ids));
        CHECK(!booster.add_bias(subset, bias, bad_ids));
        CHECK(!booster.add_bias(input, bias, bad_ids));
        CHECK(!booster.learn(bias, subset, 0));
        CHECK(!booster.learn(bias, input, 10));
        output.fill(37);
        const auto unchanged = output;
        for (std::size_t i = 0; i < input.size(); ++i) {
            for (float invalid : {inf, nan}) {
                input.fill(0);
                input[i] = invalid;
                CHECK(!booster.boost(input, output, bias));
                CHECK(output == unchanged);
                CHECK(!booster.add_bias(input, bias));
                CHECK(input[(i + 1) % 10] == 0);
            }
        }
        input.fill(-inf);
        CHECK(!booster.boost(input, output, bias));
        CHECK(output == unchanged);
        CHECK(!booster.add_bias(input, bias));
    }

    // Large token ids must retain all 32 bits in candidate comparisons and pair keys.
    dm::TransitionCounter wide({.vocabulary_size = dm::no_token, .bigram_capacity = 2,
        .trigram_capacity = 1});
    constexpr dm::Token upper = dm::no_token - 1;
    test::feed(wide, {upper, 0, upper});
    const auto snapshot = wide.lookup({upper, 0});
    CHECK(snapshot.trigram_hit() && snapshot.entries()[0].token == upper);
    const std::array<dm::Token, 8> ids{0, 1, 2, upper, 4, 5, 6, 7};
    std::array<float, 8> scores{};
    CHECK(dm::LogitBooster().boost(scores, scores, snapshot, nullptr, ids));
    test::normalized(scores);
    CHECK(scores[3] > 0.9f);
}
