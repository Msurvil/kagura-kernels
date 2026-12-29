#include "check.hpp"

#include <array>

using namespace mixed_kld;

namespace {

// Independent probability-space formulas on modest logits.
std::vector<double> probabilities(Logits logits) {
    std::vector<double> p;
    double z = 0;
    for (double x : logits) {
        p.push_back(std::exp(x));
        z += p.back();
    }
    for (double& x : p) x /= z;
    return p;
}

double kl(const std::vector<double>& p, const std::vector<double>& q) {
    double result = 0;
    for (std::size_t i = 0; i < p.size(); ++i) result += p[i] * std::log(p[i] / q[i]);
    return result;
}

void confirm(const Comparison& result, const std::vector<double>& p,
             const std::vector<double>& q, std::size_t target) {
    std::vector<double> mixture(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) mixture[i] = (p[i] + q[i]) / 2;
    NEAR(result.forward_kl, kl(p, q), 2e-14);
    NEAR(result.reverse_kl, kl(q, p), 2e-14);
    NEAR(result.jsd, 0.5 * (kl(p, mixture) + kl(q, mixture)), 2e-14);
    NEAR(result.perplexity_delta, 1 / q[target] - 1 / p[target], 2e-12);
}

void run(Backend backend) {
    Evaluator evaluator(32768, backend);
    const std::array<float, 7> fp{2, 1, 0, -1, -2, -3, -4};
    const std::array<float, 7> mid{-1, 3, 1, 2, -4, 0, -2};
    const std::array<float, 7> candidate{1, -2, -1, 1, 0, 2, 3};
    const auto p = probabilities(fp), m = probabilities(mid), q = probabilities(candidate);
    const auto result = evaluator.evaluate(fp, mid, candidate, 3);
    confirm(result.fp, p, q, 3);
    confirm(result.mid, m, q, 3);
    NEAR(result.fp_mid_kl, kl(p, m), 2e-14);
    NEAR(result.retention_gap, kl(p, q) - kl(p, m), 2e-14);
    CHECK(!result.fp.top1_agreement && !result.mid.top1_agreement);
    CHECK(result.fp.top5_overlap == 0.6 && result.mid.top5_overlap == 0.6);

    std::array<double, 7> logs{};
    log_softmax(fp, logs, backend);
    for (std::size_t i = 0; i < fp.size(); ++i) NEAR(logs[i], std::log(p[i]), 1e-14);
    const std::array<float, 7> shifted{102, 101, 100, 99, 98, 97, 96};
    const auto same = evaluator.evaluate(fp, mid, shifted, 6);
    CHECK(same.fp.forward_kl == 0 && same.fp.reverse_kl == 0 && same.fp.jsd == 0);
    CHECK(same.fp.perplexity_delta == 0);
    CHECK(same.fp.top1_agreement && same.fp.top5_overlap == 1);
    CHECK(same.retention_gap == -same.fp_mid_kl && same.retention_gap < 0);

    // A change confined to the last token must still contribute to both KLs.
    std::vector<float> uniform(32768, 0), tail(uniform);
    tail.back() = -100;
    const auto full = evaluator.evaluate(uniform, tail, tail, 0);
    const double n = static_cast<double>(uniform.size());
    NEAR(full.fp.forward_kl, 100 / n + std::log1p(-1 / n), 1e-13);
    NEAR(full.fp.reverse_kl, -std::log1p(-1 / n), 1e-13);
    CHECK(full.fp.top1_agreement && full.fp.top5_overlap == 1);
    CHECK(full.mid.forward_kl == 0 && full.retention_gap == 0);
}

} // namespace

int main() { test::backends(run); }
