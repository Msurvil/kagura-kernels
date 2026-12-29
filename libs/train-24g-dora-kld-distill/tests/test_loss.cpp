#include "support.hpp"

#include <limits>
#include <numbers>

using namespace test;

// Form the entire student softmax first and differentiate each bucket
// probability directly. This uses only standard transcendental functions.
void compare_dense(Distribution& data, dora::LossOptions options) {
    const auto n = data.logits.size();
    const auto k = data.ids.size();
    const auto count = k + (k < n);
    const long double t = options.temperature;
    Ids bucket(n, k);
    std::vector<long double> p(count), q(count), dense(n), slope(count);
    for (std::size_t i = 0; i < k; ++i) {
        bucket[data.ids[i]] = i;
        p[i] = data.probabilities[i];
    }
    if (k < n) p[k] = data.tail;
    const auto mass = std::accumulate(p.begin(), p.end(), 0.0L);
    const auto peak = *std::max_element(data.logits.begin(), data.logits.end());
    for (std::size_t i = 0; i < n; ++i)
        dense[i] = std::exp((static_cast<long double>(data.logits[i]) - peak) / t);
    const auto z = std::accumulate(dense.begin(), dense.end(), 0.0L);
    for (std::size_t i = 0; i < n; ++i) {
        dense[i] /= z;
        q[bucket[i]] += dense[i];
    }

    long double kl = 0, jsd = 0, mean = 0;
    for (std::size_t i = 0; i < count; ++i) {
        p[i] /= mass;
        const auto mix = (p[i] + q[i]) / 2;
        if (p[i] > 0) {
            kl += p[i] * std::log(p[i] / q[i]);
            jsd += p[i] * std::log(p[i] / mix) / 2;
        }
        jsd += q[i] * std::log(q[i] / mix) / 2;
        slope[i] = -options.kl_weight * p[i] / q[i]
                 + options.jsd_weight * std::log(q[i] / mix) / 2;
        mean += q[i] * slope[i];
    }
    const auto result = data.evaluate(options);
    close(result.kl, static_cast<double>(kl));
    close(result.jsd, static_cast<double>(jsd));
    close(result.total, static_cast<double>(t * t * (options.kl_weight * kl + options.jsd_weight * jsd)));
    for (std::size_t i = 0; i < n; ++i)
        close(data.gradient[i], static_cast<double>(t * dense[i] * (slope[bucket[i]] - mean)));
}

int main() {
    for (auto n : {64U, 65U, 111U, 1023U, 32001U}) {
        Distribution data(n, 64);
        compare_dense(data, {1.8, 0.9, 0.6});
        for (auto& x : data.logits) x *= 20;
        compare_dense(data, {0.5, 1.0, 1.0});
    }
    Distribution uniform(8, 4);
    uniform.logits.assign(8, 0.0);
    uniform.probabilities.assign(4, 0.125);
    uniform.tail = 0.5;
    close(uniform.evaluate().total, 0.0);
    for (auto g : uniform.gradient) close(g, 0.0);

    Distribution extreme(3, 1);
    extreme.ids = {0};
    extreme.probabilities = {0.25};
    extreme.tail = 0.75;
    extreme.logits = {1000.0, -1000.0, -1000.0 + std::log(3.0)};
    auto loss = extreme.evaluate();
    close(loss.kl, 0.25 * std::log(0.25) + 0.75 * (2000 + std::log(0.75 / 4)));
    close(extreme.gradient[0], 0.75);
    close(extreme.gradient[1], -0.75 / 4);
    close(extreme.gradient[2], -0.75 * 3 / 4);

    extreme.logits = {-1000, 1000, 1000};
    extreme.probabilities = {1};
    extreme.tail = 0;
    loss = extreme.evaluate();
    close(loss.kl, 2000 + std::numbers::ln2);
    close(loss.jsd, std::numbers::ln2);
    close(extreme.gradient[0], -1.0);
    close(extreme.gradient[1], 0.5);
    close(extreme.gradient[2], 0.5);

    const double limit = std::numeric_limits<double>::max();
    extreme.logits = {limit, -limit, -limit};
    extreme.probabilities = {1};
    extreme.tail = 1e-300;
    loss = extreme.evaluate({4, 1, 1});
    close(loss.kl, (limit / 2) * 1e-300);
    close(loss.total, (limit / 2) * 16e-300);

    Distribution tiny(7, 4);
    tiny.probabilities = {0.5, std::numeric_limits<double>::denorm_min(), 0, 0};
    tiny.tail = 0.5;
    compare_dense(tiny, {1, 1, 1});
    Distribution single(1, 1);
    close(single.evaluate().total, 0.0);
    close(single.gradient[0], 0.0);
}
