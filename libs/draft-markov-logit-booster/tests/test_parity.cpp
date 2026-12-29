#include "test_support.hpp"

#include <numeric>
#include <random>

int main() {
    std::minstd_rand random(193);
    constexpr dm::Token vocabulary = 259;
    dm::TransitionCounter counter({.vocabulary_size = vocabulary, .bigram_capacity = 64,
        .trigram_capacity = 64, .rank = 12, .half_life = 100});
    dm::LogitBooster scalar({.beta = 0.65f, .backend = dm::Backend::scalar});
    dm::LogitBooster automatic({.beta = 0.65f});
    CHECK(!scalar.uses_avx2());
    std::vector<dm::Token> tokens(vocabulary);
    std::iota(tokens.begin(), tokens.end(), 0u);
    for (std::size_t step = 0; step < 800; ++step) {
        const dm::Token next = random() % 12;
        test::feed(counter, {step % 2 ? 7u : 4u, 5, next});
        const auto bias = counter.lookup({7, 5});
        std::shuffle(tokens.begin(), tokens.end(), random);
        const std::size_t count = step % 3 == 0 ? vocabulary : 1 + step % 97;
        const std::span<const dm::Token> ids(tokens.data(), count == vocabulary ? 0 : count);
        std::vector<float> input(count);
        for (float& value : input) {
            value = static_cast<float>(random() % 18001) / 1000.0f - 9.0f;
        }
        std::vector<float> a(input), b(input);
        CHECK(automatic.add_bias(a, bias, ids));
        CHECK(scalar.add_bias(b, bias, ids));
        const auto exact = test::reference(input, bias, scalar.beta(), ids);
        for (std::size_t i = 0; i < count; ++i) {
            const auto token = ids.empty() ? static_cast<dm::Token>(i) : ids[i];
            test::near(a[i], input[i] + scalar.beta() * bias.log_probability(token), 2e-6);
            test::near(a[i], b[i], 1e-6);
        }
        dm::Features f1{}, f2{};
        CHECK(scalar.boost(input, a, bias, &f1, ids));
        CHECK(automatic.boost(input, b, bias, &f2, ids));
        test::normalized(a);
        test::normalized(b);
        for (std::size_t i = 0; i < count; ++i) {
            test::near(a[i], exact[i], 4e-7);
            test::near(b[i], a[i], 1.5e-7);
        }
        test::near(f1.entropy_drop, f2.entropy_drop, 1e-6);
        test::near(f1.top1_margin_gain, f2.top1_margin_gain, 1e-6);
        const auto previous = b;
        CHECK(automatic.boost(input, b, bias, nullptr, ids));
        CHECK(b == previous);
    }

    // Check every SIMD lane and the scalar tail near exponent underflow.
    const auto bias = counter.lookup({});
    std::vector<float> input(vocabulary);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = -static_cast<float>(i) * 0.425f;
    }
    auto copy = input;
    CHECK(scalar.boost(input, input, bias));
    CHECK(automatic.boost(copy, copy, bias));
    for (std::size_t i = 0; i < input.size(); ++i) {
        test::near(copy[i], input[i], 3e-7 * input[i] + 2e-45);
    }
}
