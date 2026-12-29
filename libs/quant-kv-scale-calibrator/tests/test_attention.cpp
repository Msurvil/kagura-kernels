#include "check.hpp"
#include "kvcal/attention.hpp"
#include <array>

namespace test {

double logistic(double x) {
    return 1 / (1 + std::exp(-x));
}

double binary_kl(double p, double q) {
    return p * std::log(p / q) + (1 - p) * std::log((1 - p) / (1 - q));
}

} // namespace test

int main() {
    const kvcal::AttentionShape shape{1, 1, 2};
    const std::array<float, 2> q{1, 1};
    const std::array<float, 4> k{1, 1, 0, 0}, v{2, -1, 0, 1}, zero{};
    const double p = test::logistic(std::sqrt(2.0));
    const auto output = kvcal::attention(shape, q, k, v);
    CHECK(test::near(output[0], 2 * p, 1e-14));
    CHECK(test::near(output[1], 1 - 2 * p, 1e-14));
    const auto exact = kvcal::verify_attention(shape, q, k, v, k, v);
    CHECK(exact.max_abs_err == 0 && exact.kl == 0 && exact.attention_kl == 0);
    CHECK(std::isinf(exact.sqnr_db) && exact.sqnr_db > 0);
    const auto r = kvcal::verify_attention(shape, q, k, v, zero, v);
    CHECK(test::near(r.max_abs_err, 2 * p - 1, 1e-14));
    CHECK(test::near(r.rmse, r.max_abs_err, 1e-14));
    CHECK(test::near(r.attention_kl, test::binary_kl(p, 0.5), 1e-14));
    CHECK(test::near(r.kl, test::binary_kl(test::logistic(4 * p - 1), test::logistic(1)), 1e-14));
    const double signal = 4 * p * p + (1 - 2 * p) * (1 - 2 * p);
    CHECK(test::near(r.sqnr_db, 10 * std::log10(signal / (2 * r.rmse * r.rmse)), 1e-12));

    const kvcal::AttentionShape grouped{2, 4, 1};
    const std::array<float, 8> query{1, -1, 0, 0, 0, 0, 0, 0};
    const std::array<float, 4> key{1, 2, -1, 3}, value{1, 4, 0, 8};
    const auto y = kvcal::attention(grouped, query, key, value);
    CHECK(test::near(y[0], test::logistic(2)) && test::near(y[1], test::logistic(-2)));
    CHECK(y[2] == 6 && y[3] == 6 && y[4] == 0.5 && y[5] == 0.5);
    const auto w = kvcal::attention_weights(grouped, query, key);
    for (auto weight : w) CHECK(test::near(weight, 0.5, 1e-15));

    // The losing probability underflows, but its log remains finite.
    const std::array<float, 1> big{1000};
    const std::array<float, 2> ref{1, -1}, reverse{-1, 1};
    const auto extreme = kvcal::verify_attention({1, 1, 1}, big, ref, ref, reverse, ref);
    CHECK(extreme.attention_kl == 2000 && extreme.max_abs_err == 2);
}
