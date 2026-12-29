#include "check.hpp"
#include "ppl_gate/gate.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace test {

// Independent construction from normalized probabilities, including the reference support.
void verify_gold(std::span<const float> ref, std::span<const float> cand, std::size_t target,
                 const ppl_gate::SampleMetrics& gold) {
    const auto n = ref.size();
    std::vector<std::size_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](auto i, auto j) { return ref[i] > ref[j]; });
    for (auto size : {n, std::min<std::size_t>(64, n)}) {
        long double sr = 0, sc = 0;
        for (std::size_t j = 0; j < size; ++j) {
            sr += std::exp(static_cast<long double>(ref[ids[j]]));
            sc += std::exp(static_cast<long double>(cand[ids[j]]));
        }
        long double kl = 0, jsd = 0;
        for (std::size_t j = 0; j < size; ++j) {
            const auto p = std::exp(static_cast<long double>(ref[ids[j]])) / sr;
            const auto q = std::exp(static_cast<long double>(cand[ids[j]])) / sc;
            kl += p * std::log(p / q);
            jsd += (p * std::log(2 * p / (p + q)) + q * std::log(2 * q / (p + q))) / 2;
        }
        test::near(size == n ? gold.full_kl : gold.top64_kl, static_cast<double>(kl), 1e-10);
        if (size == n) {
            test::near(gold.reference_nll, static_cast<double>(std::log(sr) - ref[target]));
            test::near(gold.candidate_nll, static_cast<double>(std::log(sc) - cand[target]));
            test::near(gold.jsd, static_cast<double>(jsd), 1e-11);
        }
    }
}

}  // namespace test

int main() {
    std::mt19937 rng(5849);
    const auto fraction = [&]() { return static_cast<float>(rng() >> 8) / 16777216.0f; };
    double max_error = 0;
    const auto compare = [&](double a, double b) {
        test::near(a, b, 1e-6);
        max_error = std::max(max_error, std::abs(a - b));
    };
    const auto fast = ppl_gate::avx2_available() ? ppl_gate::Backend::avx2 : ppl_gate::Backend::automatic;
    for (const auto n : {1, 2, 3, 4, 5, 6, 7, 13, 33, 63, 64, 65, 66, 67, 513, 8191, 131072}) {
        std::vector<float> a(n + 1), b(n + 1);
        const auto ref = std::span(a).subspan(1);
        const auto cand = std::span(b).subspan(1);
        for (int round = 0; round < 16; ++round) {
            for (int i = 0; i < n; ++i) {
                const float scale = round % 4 == 0 ? 100.0f : 4.0f;
                ref[i] = scale * (2 * fraction() - 1);
                cand[i] = round % 4 < 2 ? scale * (2 * fraction() - 1) :
                           ref[i] + (round % 4 == 2 ? 0.15f : 0.000001f) * (fraction() - 0.5f);
            }
            const auto target = rng() % n;
            const auto gold = ppl_gate::evaluate(ref, cand, target, ppl_gate::Backend::scalar);
            const auto actual = ppl_gate::evaluate(ref, cand, target, fast);
            if (n <= 513) test::verify_gold(ref, cand, target, gold);
            compare(actual.reference_nll, gold.reference_nll);
            compare(actual.candidate_nll, gold.candidate_nll);
            compare(actual.reference_ppl, gold.reference_ppl);
            compare(actual.candidate_ppl, gold.candidate_ppl);
            compare(actual.delta_ppl, gold.delta_ppl);
            compare(actual.full_kl, gold.full_kl);
            compare(actual.top64_kl, gold.top64_kl);
            compare(actual.jsd, gold.jsd);
            compare(actual.top5_overlap, gold.top5_overlap);
            test::require(actual.top1_flip == gold.top1_flip && actual.top5_flip == gold.top5_flip);
        }
    }
    // A high-NLL stage makes even one ulp of an ordinary stage observable in suite PPL.
    const ppl_gate::Suite suite{{{"code", "mixed"}}, {"ordinary", "extreme"}};
    ppl_gate::GateConfig config;
    config.bootstrap_replicates = 8;
    std::mt19937 mixed(77234);
    for (int iteration = 0; iteration < 64; ++iteration) {
        std::vector<float> ref(79), cand(79);
        for (auto& x : ref) x = static_cast<float>(static_cast<int>(mixed() % 2000) - 1000) * 0.001f;
        for (auto& x : cand) x = static_cast<float>(static_cast<int>(mixed() % 2000) - 1000) * 0.001f;
        const auto run = [&](ppl_gate::Backend backend) {
            ppl_gate::QuantRegressionGate gate(suite, config, backend);
            gate.observe(0, 0, ref, cand, 0);
            const float extreme[] = {-50, 50};
            gate.observe(0, 1, extreme, extreme, 0);
            return gate.finish("mixed").overall;
        };
        const auto scalar = run(ppl_gate::Backend::scalar);
        const auto actual = run(fast);
        compare(scalar.reference_ppl, actual.reference_ppl);
        compare(scalar.candidate_ppl, actual.candidate_ppl);
        compare(scalar.delta_ppl, actual.delta_ppl);
        compare(scalar.ppl_delta_pct, actual.ppl_delta_pct);
        test::near(actual.delta_ppl, actual.candidate_ppl - actual.reference_ppl, 0);
    }
    std::cout << (ppl_gate::avx2_available() ? "AVX2/FMA" : "scalar fallback")
              << " vs FP64 max_abs_err=" << max_error << '\n';
}
