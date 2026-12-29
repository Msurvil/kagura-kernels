#include "test_support.hpp"

int main() {
    for (dm::Token vocabulary : {1, 2, 7, 8, 9, 33, 32768, 65536, 131072, 131079}) {
        dm::TransitionCounter counter({.vocabulary_size = vocabulary, .bigram_capacity = 2,
            .trigram_capacity = 2});
        const dm::Token last = vocabulary - 1;
        test::feed(counter, {0, 0, last});
        const auto bias = counter.lookup({0, 0});
        for (auto backend : {dm::Backend::scalar, dm::Backend::automatic}) {
            dm::LogitBooster booster({.beta = 0.75f, .backend = backend});
            std::vector<float> input(vocabulary, 0.0f);
            std::vector<float> output(vocabulary);
            for (int mode = 0; mode < 5; ++mode) {
                for (dm::Token i = 0; i < vocabulary; ++i) {
                    switch (mode) {
                    case 0: input[i] = 0.0f; break;
                    case 1: input[i] = static_cast<float>(i % 401) / 4 - 100.0f; break;
                    case 2: input[i] = -std::numeric_limits<float>::max(); break;
                    case 3: input[i] = i == 0 ? 1e30f : -1e30f; break;
                    default: input[i] = i == 0 ? 3.0f : -std::numeric_limits<float>::infinity();
                    }
                }
                const auto exact = test::reference(input, bias, booster.beta());
                CHECK(booster.boost(input, output, bias));
                test::normalized(output);
                for (std::size_t i = 0; i < output.size(); ++i) {
                    test::near(output[i], exact[i], 2e-6 * exact[i] + 1e-13);
                    if (mode == 4 && i != 0) {
                        CHECK(output[i] == 0);
                    }
                }
                CHECK(booster.boost(input, input, bias));
                CHECK(output == input);
            }
        }
    }

    dm::TransitionCounter disabled({.vocabulary_size = 131072, .bigram_capacity = 0,
        .trigram_capacity = 0});
    std::vector<float> flat(131072);
    CHECK(dm::LogitBooster().boost(flat, flat, disabled.lookup()));
    CHECK(std::all_of(flat.begin(), flat.end(), [](float p) { return p == 1.0f / 131072; }));

    // Near-unit transitions should preserve a tiny raw input logit.
    dm::TransitionCounter certain({.vocabulary_size = 10, .bigram_capacity = 1,
        .trigram_capacity = 0, .prior_mass = 1e-30f});
    test::feed(certain, {0, 3});
    const auto bias = certain.lookup({dm::no_token, 0});
    constexpr std::array<dm::Token, 9> ids{4, 3, 2, 1, 0, 5, 6, 7, 8};
    for (auto backend : {dm::Backend::scalar, dm::Backend::automatic}) {
        dm::LogitBooster booster({.beta = 1, .backend = backend});
        std::array<float, 10> input{};
        std::array<float, 9> subset{};
        input[3] = subset[1] = 1e-7f;
        CHECK(booster.add_bias(input, bias));
        CHECK(booster.add_bias(subset, bias, ids));
        test::near(input[3], 1e-7, 1e-12);
        test::near(subset[1], 1e-7, 1e-12);
    }
}
