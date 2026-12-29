#include "check.hpp"
#include "ppl_gate/metrics.hpp"

#include <array>
#include <numbers>

int main() {
    const std::array<float, 2> a{1, 0}, b{0, 2};
    const double p = std::numbers::e / (1 + std::numbers::e);
    const double q = 1 / (1 + std::exp(2.0));
    const double m = (p + q) / 2;
    const auto kl = [](double x, double y) {
        return x * std::log(x / y) + (1 - x) * std::log((1 - x) / (1 - y));
    };
    for (auto path : {ppl_gate::Backend::scalar, ppl_gate::Backend::automatic}) {
        const auto stats = ppl_gate::evaluate(a, b, 0, path);
        const auto reverse = ppl_gate::evaluate(b, a, 0, path);
        test::near(stats.reference_nll, -std::log(p));
        test::near(stats.candidate_nll, -std::log(q));
        test::near(stats.reference_ppl, 1 / p);
        test::near(stats.candidate_ppl, 1 / q);
        test::near(stats.delta_ppl, 1 / q - 1 / p);
        test::near(stats.full_kl, kl(p, q));
        test::near(reverse.full_kl, kl(q, p));
        test::near(stats.top64_kl, stats.full_kl, 0);
        test::near(stats.jsd, (kl(p, m) + kl(q, m)) / 2);
        test::near(stats.jsd, reverse.jsd);
        test::require(stats.top1_flip && !stats.top5_flip);
        test::near(stats.top5_overlap, 1);

        const std::array<float, 9> uniform{};
        auto u = ppl_gate::evaluate(uniform, uniform, 8, path);
        test::near(u.reference_nll, std::log(9.0));
        test::near(u.candidate_ppl, 9);
        test::near(u.delta_ppl, 0, 0);
        test::near(u.jsd, 0, 0);
        test::near(u.full_kl, 0, 0);
        test::require(!u.top1_flip && !u.top5_flip);
        const std::array<float, 5> c{-5, -2, 3, 1, 0}, shifted{0, 3, 8, 6, 5};
        auto s = ppl_gate::evaluate(c, shifted, 4, path);
        test::near(s.delta_ppl, 0, 0);
        test::near(s.full_kl, 0, 0);
        test::near(s.jsd, 0, 0);
    }
}
