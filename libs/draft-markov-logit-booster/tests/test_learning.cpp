#include "test_support.hpp"

int main() {
    dm::TransitionCounter counter({.vocabulary_size = 6, .bigram_capacity = 8,
        .trigram_capacity = 8, .half_life = 0});
    test::feed(counter, {1, 2, 3});
    test::feed(counter, {1, 2, 4});
    test::feed(counter, {1, 2, 3});
    const auto bias = counter.lookup({1, 2});
    const std::array<float, 6> logits{0.1f, 0.25f, -1, 0, -0.1f, 1};
    std::array<float, 6> output{};
    dm::LogitBooster booster({.beta = 0.5f, .learning_rate = 0.1f, .max_beta = 1});
    for (dm::Token target : {3, 5}) {
        CHECK(booster.boost(logits, output, bias));
        const double before = booster.beta();
        constexpr double h = 1e-5;
        const auto plus = test::reference(logits, bias, before + h);
        const auto minus = test::reference(logits, bias, before - h);
        const double derivative = (std::log(minus[target]) - std::log(plus[target])) / (2 * h);
        CHECK(booster.learn(bias, output, target));
        test::near(booster.beta(), before - 0.1 * derivative, 6e-8);
        const auto previous = output[target];
        CHECK(booster.boost(logits, output, bias));
        CHECK(output[target] > previous);
    }

    for (int step = 0; step < 200; ++step) {
        CHECK(booster.boost(logits, output, bias));
        CHECK(booster.learn(bias, output, step < 100 ? 3 : 0));
        if (step == 99) {
            CHECK(booster.beta() == 1.0f);
        }
    }
    CHECK(booster.beta() == 0.0f);

    std::array<dm::Token, 3> ids{4, 0, 3};
    std::array<float, 3> subset{0, 0, 0};
    CHECK(booster.boost(subset, subset, bias, nullptr, ids));
    CHECK(!booster.learn(bias, subset, 2, ids));
    CHECK(booster.beta() == 0.0f);
    CHECK(booster.learn(bias, subset, 3, ids));
    test::near(booster.beta(), 0.1 * (bias.delta(3) - (bias.delta(3) + bias.delta(4)) / 3), 1e-8);

    const auto cold = counter.lookup({});
    const float beta = booster.beta();
    CHECK(booster.boost(logits, output, cold));
    CHECK(booster.learn(cold, output, 0));
    CHECK(booster.beta() == beta);
}
