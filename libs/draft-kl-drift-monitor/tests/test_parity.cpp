#include "draft_kl/metrics.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>

namespace test {

// Direct definitions, independent of the monitor's per-bin entropy kernel.
template<class Range>
draft_kl::Metrics reference(const Range& p, const Range& q) {
    const auto ps = std::accumulate(p.begin(), p.end(), 0.0L);
    const auto qs = std::accumulate(q.begin(), q.end(), 0.0L);
    long double kl = 0, jsd = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const long double a = p[i] / ps, b = q[i] / qs;
        const long double m = (a + b) / 2;
        if (a > 0) {
            kl += a * std::log(a / b);
            jsd += a * std::log(a / m) / 2;
        }
        if (b > 0) {
            jsd += b * std::log(b / m) / 2;
        }
    }
    const auto match = std::max_element(p.begin(), p.end()) - p.begin() ==
                       std::max_element(q.begin(), q.end()) - q.begin();
    return {static_cast<double>(kl), static_cast<double>(jsd), match};
}

template<class Range>
void normalize(Range& values) {
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    for (auto& value : values) {
        value = static_cast<typename Range::value_type>(value / sum);
    }
}

void check_result(draft_kl::Metrics actual, draft_kl::Metrics expected) {
    CHECK(actual.valid());
    CHECK(test::close(actual.kl, expected.kl, 2e-12));
    CHECK(test::close(actual.jsd, expected.jsd, 2e-12));
    CHECK(actual.top1_match == expected.top1_match);
}

}  // namespace test

int main() {
    std::mt19937 rng(51287);
    for (std::size_t k = 16; k <= 64; ++k) {
        std::array<double, 193> p{}, q{};
        std::vector<draft_kl::TokenProbability> a(k), b(k);
        for (int trial = 0; trial < 32; ++trial) {
            for (std::size_t i = 0; i < k; ++i) {
                p[3 * i] = static_cast<double>(rng() % 100);
                q[3 * i] = static_cast<double>(1 + rng() % 100);
            }
            test::normalize(p);
            test::normalize(q);
            for (std::size_t i = 0; i < k; ++i) {
                const auto id = static_cast<std::uint32_t>(3 * i);
                a[i] = {id, p[id]};
                b[i] = {id, q[id]};
            }
            std::shuffle(a.begin(), a.end(), rng);
            std::shuffle(b.begin(), b.end(), rng);
            const auto dense = draft_kl::measure_dense(p, q);
            const auto sparse = draft_kl::measure_top_k(a, b);
            test::check_result(dense, test::reference(p, q));
            test::check_result(sparse, dense);
            CHECK(sparse.kl == dense.kl && sparse.jsd == dense.jsd);
        }
    }

    std::vector<float> p(65537), q(65537);
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = static_cast<float>(rng() % 2048);
        q[i] = static_cast<float>(1 + rng() % 2048);
    }
    test::normalize(p);
    test::normalize(q);
    test::check_result(draft_kl::measure_dense(p, q), test::reference(p, q));
}
