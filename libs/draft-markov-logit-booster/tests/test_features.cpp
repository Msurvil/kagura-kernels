#include "test_support.hpp"

#include <functional>

namespace test {

double entropy(std::span<const double> probabilities) {
    double value = 0.0;
    for (double p : probabilities) {
        if (p > 0.0) {
            value -= p * std::log(p);
        }
    }
    return value;
}

double margin(std::vector<double> probabilities) {
    std::sort(probabilities.begin(), probabilities.end(), std::greater<>{});
    return probabilities[0] - probabilities[1];
}

} // namespace test

int main() {
    dm::TransitionCounter counter({.vocabulary_size = 9, .bigram_capacity = 4,
        .trigram_capacity = 4});
    test::feed(counter, {1, 2, 3});
    const auto bias = counter.lookup({1, 2});
    dm::LogitBooster booster({.beta = 0.7f});
    dm::Features features{};
    std::array<float, 9> input{};
    for (int mode = 0; mode < 3; ++mode) {
        input.fill(0);
        if (mode == 1) {
            input[8] = 2.0f;
            input[0] = -std::numeric_limits<float>::infinity();
        } else if (mode == 2) {
            input.fill(-std::numeric_limits<float>::infinity());
            input[3] = 0;
        }
        const auto before = test::reference(input, bias, 0);
        const auto after = test::reference(input, bias, booster.beta());
        CHECK(booster.boost(input, input, bias, &features));
        CHECK(features.bigram_hit && features.trigram_hit);
        test::near(features.entropy_drop, test::entropy(before) - test::entropy(after), 1e-7);
        test::near(features.top1_margin_gain, test::margin(after) - test::margin(before), 1e-7);
        if (mode == 0) {
            CHECK(features.top1_margin_gain > 0.0 && features.entropy_drop > 0.0);
        } else if (mode == 1) {
            CHECK(features.top1_margin_gain < 0.0 && features.entropy_drop < 0.0);
        }
    }

    input.fill(0);
    CHECK(booster.boost(input, input, counter.lookup({4, 2}), &features));
    CHECK(features.bigram_hit && !features.trigram_hit);
    CHECK(booster.boost(input, input, counter.lookup({}), &features));
    CHECK(!features.bigram_hit && !features.trigram_hit);
    test::near(features.entropy_drop, 0, 1e-7);
    test::near(features.top1_margin_gain, 0, 1e-7);
}
