#include "support.hpp"

int main() {
    using namespace tk64;
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto high = std::numeric_limits<float>::max();
    std::vector<float> x(63);
    auto reject_logits = [&] { test::throws<std::invalid_argument>([&] { (void)extract_top64(x); }); };
    auto reject_weights = [&] { test::throws<std::invalid_argument>([&] { (void)extract_probabilities(x); }); };
    reject_logits();
    reject_weights();
    x.clear();
    reject_logits();
    x.resize(139);
    reject_weights();
    auto uniform = extract_top64(x);
    CHECK(std::abs(uniform.p_tail - 75.0 / 139) < 1e-15);
    CHECK(std::abs(uniform.logsumexp - std::log(139.0)) < 1e-15);
    for (std::size_t i = 0; i < k; ++i) CHECK(uniform.ids[i] == i);
    x[0] = 1;
    for (const auto pos : {1, 63, 64, 73, 135, 138}) {
        for (float invalid : {nan, inf}) {
            x[pos] = invalid;
            reject_logits();
            reject_weights();
        }
        x[pos] = -1;
        reject_weights();
        x[pos] = 0;
    }
    auto weights = extract_probabilities(x);
    CHECK(weights.logits[1] == -inf);
    CHECK(weights.logsumexp == 0 && weights.p_tail == 0);
    CHECK(weights.probabilities()[0] == 1);

    std::fill(x.begin(), x.end(), -inf);
    reject_logits();
    x.back() = -high;
    auto masked = extract_top64(x);
    CHECK(masked.ids[0] == x.size() - 1 && masked.logits[1] == -inf);
    CHECK(masked.p_tail == 0 && masked.logsumexp == -high);
    CHECK(masked.log_probabilities()[1] == -inf);
    std::fill(x.begin(), x.end(), high);
    auto extreme = extract_top64(x);
    CHECK(extreme.logsumexp == high);
    CHECK(std::abs(extreme.probabilities()[0] - 1.0 / x.size()) < 1e-17);

    std::fill(x.begin(), x.end(), -100);
    x.back() = 0;
    auto peaked = extract_top64(x);
    CHECK(std::abs(peaked.p_tail / (75 * std::exp(-100.0)) - 1) < 2e-15);
    CHECK(std::abs(peaked.logsumexp / (138 * std::exp(-100.0)) - 1) < 2e-15);
    CHECK(peaked.p_tail > 0);
    x.resize(64);
    CHECK(extract_top64(x).p_tail == 0);
    x.assign(65, std::numeric_limits<float>::denorm_min());
    auto tiny = extract_probabilities(x);
    CHECK(std::abs(tiny.p_tail - 1.0 / 65) < 1e-16);

    x.assign(32768, -750);
    x[0] = 0;
    const auto subnormal = extract_top64(x);
    const double unit = std::numeric_limits<double>::denorm_min();
    const double expected = (32768 - k) * std::exp(-375.0) * std::exp(-375.0);
    CHECK(expected > 0);
    CHECK(std::abs(subnormal.p_tail - expected) <= unit);
    CHECK(std::abs(subnormal.logsumexp - 32767 * std::exp(-375.0) * std::exp(-375.0)) <= unit);
    CHECK(subnormal.log_probabilities()[1] == -750);
}
