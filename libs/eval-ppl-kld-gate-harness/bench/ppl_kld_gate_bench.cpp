#include "ppl_gate/gate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

constexpr std::size_t prompts = 12;
constexpr std::size_t stages = 9;
constexpr std::size_t samples = prompts * stages;
constexpr std::size_t vocabulary = 131072;
constexpr std::size_t count = samples * vocabulary;
constexpr std::size_t repeats = 5;

struct Data {
    ppl_gate::Suite suite;
    std::vector<float> reference, candidate;
    std::array<std::size_t, samples> targets{};

    Data() : reference(count), candidate(count) {
        constexpr std::array categories{"code", "math", "logic", "long-ctx"};
        for (std::size_t i = 0; i < prompts; ++i)
            suite.prompts.push_back({categories[i % categories.size()], "prompt" + std::to_string(i)});
        for (std::size_t i = 0; i < stages; ++i)
            suite.stages.push_back("stage" + std::to_string(i));

        std::mt19937 rng(2026);
        const auto noise = [&] { return static_cast<float>(rng() >> 8) / 8388608.0f - 1.0f; };
        for (std::size_t i = 0; i < count; ++i) {
            reference[i] = 2.5f * noise();
            candidate[i] = reference[i] + 0.125f * noise();
        }
        for (auto& target : targets) target = rng() % vocabulary;
    }
};

struct Result {
    std::array<ppl_gate::SampleMetrics, samples> metrics;
    ppl_gate::Report report;
    double ms;
};

Result run(const Data& data, ppl_gate::Backend backend) {
    using Clock = std::chrono::steady_clock;
    Result out{};
    const auto start = Clock::now();
    ppl_gate::QuantRegressionGate gate(data.suite, {}, backend);
    for (std::size_t i = 0; i < samples; ++i) {
        out.metrics[i] = gate.observe(i / stages, i % stages,
            std::span(data.reference).subspan(i * vocabulary, vocabulary),
            std::span(data.candidate).subspan(i * vocabulary, vocabulary), data.targets[i]);
    }
    out.report = gate.finish("synthetic");
    out.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}

double max_error(const Result& reference, const Result& fast) {
    double maximum = 0;
    const auto check = [&](double a, double b) {
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Non-finite result");
        maximum = std::max(maximum, std::abs(a - b));
    };
    for (std::size_t i = 0; i < samples; ++i) {
        const auto& a = reference.metrics[i];
        const auto& b = fast.metrics[i];
        check(a.reference_nll, b.reference_nll);
        check(a.candidate_nll, b.candidate_nll);
        check(a.reference_ppl, b.reference_ppl);
        check(a.candidate_ppl, b.candidate_ppl);
        check(a.delta_ppl, b.delta_ppl);
        check(a.full_kl, b.full_kl);
        check(a.top64_kl, b.top64_kl);
        check(a.jsd, b.jsd);
        check(a.top5_overlap, b.top5_overlap);
        check(a.top1_flip, b.top1_flip);
        check(a.top5_flip, b.top5_flip);
    }
    const auto& a = reference.report.overall;
    const auto& b = fast.report.overall;
    check(a.candidate_ppl, b.candidate_ppl);
    check(a.reference_ppl, b.reference_ppl);
    check(a.delta_ppl, b.delta_ppl);
    check(a.ppl_delta_pct, b.ppl_delta_pct);
    check(a.full_kl.mean, b.full_kl.mean);
    check(a.full_kl.p95, b.full_kl.p95);
    check(a.full_kl.maximum, b.full_kl.maximum);
    check(a.mean_jsd, b.mean_jsd);
    check(reference.report.verdict == fast.report.verdict, true);
    return maximum;
}

void print_result(const char* name, std::array<double, repeats> times) {
    std::sort(times.begin(), times.end());
    const double ms = times[repeats / 2];
    std::cout << std::fixed << std::setprecision(3) << name << "  " << ms << " ms/suite  "
              << count / (ms * 1000) << " Mlogits/s\n";
}

}  // namespace

int main() {
    const Data data;
    const bool simd = ppl_gate::avx2_available();
    std::cout << "108 samples x V=131072, median of " << repeats << " runs after warmup\n";
    const auto gold = run(data, ppl_gate::Backend::scalar);
    if (simd) {
        const auto error = max_error(gold, run(data, ppl_gate::Backend::avx2));
        std::cout << "max_abs_err=" << error << '\n';
        if (error > 1e-6) return 1;
    }
    std::array<double, repeats> scalar{}, vectorized{};
    for (std::size_t i = 0; i < repeats; ++i) {
        scalar[i] = run(data, ppl_gate::Backend::scalar).ms;
        if (simd) vectorized[i] = run(data, ppl_gate::Backend::avx2).ms;
    }
    print_result("Scalar FP64", scalar);
    if (simd) print_result("AVX2/FMA   ", vectorized);
    else std::cout << "AVX2/FMA unavailable\n";
}
