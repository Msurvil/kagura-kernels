#include "check.hpp"

#include <algorithm>
#include <random>

using namespace mixed_kld;

namespace {

double worst = 0;

void compare(double reference, double actual) {
    NEAR(actual, reference, 1e-6);
    worst = std::max(worst, std::abs(reference - actual));
}

void compare(const Comparison& reference, const Comparison& actual) {
    compare(reference.forward_kl, actual.forward_kl);
    compare(reference.reverse_kl, actual.reverse_kl);
    compare(reference.jsd, actual.jsd);
    compare(reference.perplexity_delta, actual.perplexity_delta);
    CHECK(reference.top1_agreement == actual.top1_agreement);
    CHECK(reference.top5_overlap == actual.top5_overlap);
}

void check_case(Evaluator& gold, Evaluator& fast, Logits fp, Logits mid, Logits c,
                std::size_t target) {
    const auto reference = gold.evaluate(fp, mid, c, target);
    const auto actual = fast.evaluate(fp, mid, c, target);
    compare(reference.fp, actual.fp);
    compare(reference.mid, actual.mid);
    compare(reference.fp_mid_kl, actual.fp_mid_kl);
    compare(reference.retention_gap, actual.retention_gap);
    compare(reference.fp_nll, actual.fp_nll);
    compare(reference.mid_nll, actual.mid_nll);
    compare(reference.candidate_nll, actual.candidate_nll);

    std::vector<double> expected(c.size()), output(c.size());
    for (Logits row : {fp, mid, c}) {
        log_softmax(row, expected, gold.backend());
        log_softmax(row, output, fast.backend());
        double sum = 0;
        for (std::size_t i = 0; i < row.size(); ++i) {
            compare(expected[i], output[i]);
            sum += std::exp(output[i]);
        }
        NEAR(sum, 1, 1e-10);
    }
}

} // namespace

int main() {
    constexpr std::size_t largest = 152 * 1024;
    Evaluator gold(largest, Backend::scalar), fast(largest);
    CHECK(fast.backend() == (avx2_available() ? Backend::avx2 : Backend::scalar));
    std::mt19937 random(8234);
    const auto symmetric = [&] {
        return static_cast<float>(random() >> 8) * 0x1p-23f - 1.0f;
    };
    for (std::size_t n : {1, 2, 3, 4, 5, 7, 8, 17, 31, 257, 4099, 32768, 49153,
                          65534, 131072, 152000, 155647, 155648}) {
        std::vector<float> fp(n), mid(n), c(n);
        for (std::size_t i = 0; i < n; ++i) {
            fp[i] = 100 * symmetric();
            mid[i] = 100 * symmetric();
            c[i] = 100 * symmetric();
        }
        fp[0] = mid[0] = c[0] = 100;
        c[n - 1] = -100;
        check_case(gold, fast, fp, mid, c, n - 1);
        check_case(gold, fast, fp, mid, c, 0);

        for (std::size_t i = 0; i < n; ++i) {
            fp[i] = 4 * symmetric();
            mid[i] = std::round(fp[i] * 8) / 8;
            c[i] = std::round((fp[i] + symmetric()) * 4) / 4;
        }
        check_case(gold, fast, fp, mid, c, n / 2);
        // Stay just inside the vector loss range to stress exp amplification.
        std::fill(fp.begin(), fp.end(), 0);
        std::fill(mid.begin(), mid.end(), 0);
        std::fill(c.begin(), c.end(), 0);
        c.back() = static_cast<float>(std::log(static_cast<double>(n)) - 14.99);
        check_case(gold, fast, fp, mid, c, n - 1);
        // Rare only after accounting for the partition function.
        c.back() = -12;
        check_case(gold, fast, fp, mid, c, n - 1);
    }
    std::cout << (avx2_available() ? "AVX2/FMA" : "scalar fallback")
              << " max_abs_err = " << std::setprecision(12) << worst << '\n';
}
