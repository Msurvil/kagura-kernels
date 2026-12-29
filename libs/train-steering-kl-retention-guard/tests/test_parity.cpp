#include "support.hpp"

#include <numeric>

// Independent oracle using direct softmax, explicit mixture and sorted token ids.
rg::SampleScore reference(const rg::Domain& d, std::size_t row, long double alpha) {
    using Real = long double;
    const auto n = d.vocabulary;
    std::vector<Real> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = d.base_logits[row * n + i];
        b[i] = a[i] + alpha * d.direction[row * n + i];
    }
    auto top = [&](const auto& logits) {
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        const auto k = std::min<std::size_t>(5, n);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](auto i, auto j) {
            return logits[i] == logits[j] ? i < j : logits[i] > logits[j];
        });
        order.resize(k);
        return order;
    };
    const auto before = top(a);
    const auto after = top(b);
    auto normalize = [](auto& logits) {
        const auto peak = *std::max_element(logits.begin(), logits.end());
        Real z = 0;
        for (auto x : logits) z += std::exp(x - peak);
        const Real log_z = peak + std::log(z);
        for (auto& x : logits) x -= log_z;
    };
    normalize(a);
    normalize(b);
    Real kl = 0, jsd = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const Real p = std::exp(a[i]), q = std::exp(b[i]);
        const Real mean = (p + q) / 2;
        kl += p * (a[i] - b[i]);
        if (p > 0) jsd += p * std::log(p / mean) / 2;
        if (q > 0) jsd += q * std::log(q / mean) / 2;
    }
    int shared = 0;
    for (auto token : before) shared += std::find(after.begin(), after.end(), token) != after.end();
    const auto label = d.labels[row];
    return {double(kl), double(jsd), double(before.front() == after.front()),
            shared / double(before.size()), double(a[label.truth] - b[label.truth]),
            double(b[label.target] - a[label.target])};
}

void compare(const rg::SampleScore& score, const rg::SampleScore& oracle) {
    close_to(score.kl, oracle.kl);
    close_to(score.jsd, oracle.jsd);
    close_to(score.target_shift, oracle.target_shift);
    close_to(score.log_perplexity_ratio, oracle.log_perplexity_ratio);
    CHECK(score.top1_preserve == oracle.top1_preserve && score.top5_overlap == oracle.top5_overlap);
    CHECK(score.kl >= 0 && score.jsd >= 0);
}

int main() {
    const auto fast = rg::avx2_fma_available() ? rg::Backend::avx2_fma : rg::Backend::automatic;
    for (auto n : {1, 2, 3, 4, 5, 6, 7, 16, 31, 257, 1026, 32768}) {
        auto d = generated(n, 3, 7919u + n);
        const rg::ProbeSuite suite({d});
        for (double alpha : {0.0, 1e-7, 0.01, 0.125, 1.0, 17.0, 512.0}) {
            std::array<rg::SampleScore, 3> scalar{}, simd{}, repeated{};
            suite.score_batch(0, alpha, scalar, rg::Backend::scalar);
            suite.score_batch(0, alpha, simd, fast);
            suite.score_batch(0, alpha, repeated);
            for (std::size_t i = 0; i < 3; ++i) {
                compare(scalar[i], reference(d, i, alpha));
                compare(simd[i], scalar[i]);
                CHECK(repeated[i].kl == simd[i].kl && repeated[i].jsd == simd[i].jsd);
            }
        }
    }
}
