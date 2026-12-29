#include "check.hpp"

#include <algorithm>
#include <array>
#include <numeric>

using namespace mixed_kld;

namespace {

void verify(const Statistics& statistics, const std::vector<Sample>& samples, auto extract) {
    std::vector<double> values;
    for (const auto& sample : samples) values.push_back(extract(sample));
    const double n = static_cast<double>(values.size());
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / n;
    double m2 = 0;
    for (double x : values) m2 += (x - mean) * (x - mean);
    std::sort(values.begin(), values.end());
    NEAR(statistics.mean, mean, 1e-10);
    NEAR(statistics.variance, m2 / (n - 1), 1e-8);
    CHECK(statistics.p95 == values[values.size() - 1 - values.size() / 20]);
    CHECK(statistics.maximum == values.back());
}

void check_summary(const Summary& actual, const std::vector<Sample>& samples) {
    CHECK(actual.count == samples.size());
    verify(actual.fp_mid_kl, samples, [](const Sample& x) { return x.fp_mid_kl; });
    verify(actual.retention_gap, samples, [](const Sample& x) { return x.retention_gap; });
    for (bool fp : {true, false}) {
        const auto& teacher = fp ? actual.fp : actual.mid;
        auto pair = [fp](const Sample& s) { return fp ? s.fp : s.mid; };
        verify(teacher.forward_kl, samples, [&](const Sample& x) { return pair(x).forward_kl; });
        verify(teacher.reverse_kl, samples, [&](const Sample& x) { return pair(x).reverse_kl; });
        verify(teacher.jsd, samples, [&](const Sample& x) { return pair(x).jsd; });
        verify(teacher.top5_overlap, samples, [&](const Sample& x) { return pair(x).top5_overlap; });
        verify(teacher.perplexity_delta, samples,
               [&](const Sample& x) { return pair(x).perplexity_delta; });
        double flips = 0, teacher_nll = 0, candidate_nll = 0;
        for (const auto& x : samples) {
            flips += !pair(x).top1_agreement;
            teacher_nll += fp ? x.fp_nll : x.mid_nll;
            candidate_nll += x.candidate_nll;
        }
        const double n = static_cast<double>(samples.size());
        CHECK(teacher.flip_rate == flips / n);
        NEAR(teacher.corpus_perplexity_delta,
             std::exp(candidate_nll / n) - std::exp(teacher_nll / n), 1e-11);
    }
}

} // namespace

int main() {
    DualTeacherGate full(7, 3);
    GateConfig config;
    config.reservoir_size = 23;
    DualTeacherGate sampled(7, 3, config);
    std::array<std::vector<Sample>, 3> stages;
    std::vector<Sample> all;
    const std::array<float, 7> fp{1, 2, 0, -1, 0, -2, 0}, mid{2, 1, 0, 0, -1, 0, 0};
    double p95 = 0;
    for (int pass = 0; pass < 2; ++pass) {
        sampled.reset();
        CHECK(!sampled.summary() && !sampled.stage_summary(0));
        for (std::size_t i = 0; i < 723; ++i) {
            auto c = mid;
            c[i % 7] = static_cast<float>(i) / 150;
            const std::size_t stage = i % 3;
            if (pass == 0) {
                auto x = full.observe(stage, fp, mid, c, (i + 2) % 7).metrics;
                all.push_back(x);
                stages[stage].push_back(x);
            }
            sampled.observe(stage, fp, mid, c, (i + 2) % 7);
            if (pass == 0 && i % 13 == 0) CHECK(sampled.summary()->count == i + 1);
            if (i == 0) CHECK(sampled.summary()->mid.jsd.variance == 0);
        }
        const auto result = sampled.summary().value();
        CHECK(result.fp.forward_kl.mean == full.summary()->fp.forward_kl.mean);
        CHECK(result.retention_gap.maximum == full.summary()->retention_gap.maximum);
        CHECK(result.mid.jsd.variance == full.summary()->mid.jsd.variance);
        CHECK(result.fp.forward_kl.p95 <= result.fp.forward_kl.maximum);
        // Later samples must have replaced some of the original 23.
        CHECK(result.fp.forward_kl.p95 > 1);
        if (pass == 0) p95 = result.fp.forward_kl.p95;
        else CHECK(result.fp.forward_kl.p95 == p95);
    }
    check_summary(full.summary().value(), all);
    for (std::size_t stage = 0; stage < 3; ++stage) {
        check_summary(full.stage_summary(stage).value(), stages[stage]);
    }
}
