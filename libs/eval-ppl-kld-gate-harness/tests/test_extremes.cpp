#include "check.hpp"
#include "ppl_gate/metrics.hpp"

#include <numbers>
#include <vector>

int main() {
    constexpr std::size_t n = 131072;
    for (auto path : {ppl_gate::Backend::scalar, ppl_gate::Backend::automatic}) {
        std::vector<float> a(n, -100), b(n, -100);
        const auto flat = ppl_gate::evaluate(a, b, 1, path);
        test::near(flat.reference_ppl, n, 1e-8);
        a.front() = 100;
        b.back() = 100;
        auto opposed = ppl_gate::evaluate(a, b, 0, path);
        test::near(opposed.reference_nll, 0);
        test::near(opposed.candidate_nll, 200);
        test::near(opposed.reference_ppl, 1);
        test::near(opposed.candidate_ppl, std::exp(200.0), 0);
        test::near(opposed.delta_ppl, std::exp(200.0) - 1, 0);
        test::near(opposed.full_kl, 200);
        test::near(opposed.top64_kl, std::log(64.0));
        test::near(opposed.jsd, std::numbers::ln2);
        test::near(opposed.top5_overlap, 0.8);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = i % 2 ? 100 : -100;
            b[i] = -a[i];
        }
        auto alternating = ppl_gate::evaluate(a, b, n - 1, path);
        test::near(alternating.full_kl, 200, 1e-10);
        test::near(alternating.top64_kl, 0);
        test::near(alternating.jsd, std::numbers::ln2);
        test::near(alternating.top5_overlap, 0);
        test::require(std::isfinite(alternating.delta_ppl));

        a = {0, -1000, -5000, 0, -1};
        b = {0, -9000, -5000, -1000, -1};
        const auto underflow = ppl_gate::evaluate(a, b, 0, path);
        test::require(std::isfinite(underflow.full_kl) && underflow.full_kl > 100);
        test::require(underflow.jsd > 0 && underflow.jsd < std::numbers::ln2);
    }
}
