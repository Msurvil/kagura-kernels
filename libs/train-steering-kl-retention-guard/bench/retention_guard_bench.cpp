#include <retention_guard/guard.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <utility>

namespace rg = retention_guard;
using Clock = std::chrono::steady_clock;

namespace {

constexpr std::size_t rows = 512;
constexpr std::size_t vocabulary = 32768;
constexpr std::size_t candidates = 16;
constexpr double alpha_max = 1.5;
constexpr rg::Bounds bounds{0.04, 0.90, 0.20};
constexpr rg::SearchOptions options{alpha_max, 1e-4};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

rg::ProbeSuite make_suite() {
    std::uint32_t state = 1729;
    auto unit = [&] {
        state = 1664525u * state + 1013904223u;
        return float(state >> 8) * 0x1p-24f;
    };
    std::vector<rg::Domain> domains;
    for (auto name : {"code", "math", "reasoning"}) {
        const float response = 0.8f + 0.2f * float(domains.size());
        auto& d = domains.emplace_back(rg::Domain{name, vocabulary, {}, {}, {}});
        d.base_logits.resize(rows * vocabulary);
        d.direction.resize(rows * vocabulary);
        d.labels.reserve(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            const auto begin = i * vocabulary;
            for (auto j = begin; j < begin + vocabulary; ++j) {
                d.base_logits[j] = 8 * unit() - 4;
                d.direction[j] = response * (2 * unit() - 1);
            }
            const auto truth = 61 * i % vocabulary;
            const auto target = (truth + 19) % vocabulary;
            d.labels.push_back({truth, target});
            d.base_logits[begin + truth] = 10;
            d.direction[begin + truth] = 0;
            d.base_logits[begin + target] = 9.75f - 1.5f * unit();
            d.direction[begin + target] = response;
        }
    }
    return rg::ProbeSuite(std::move(domains));
}

}  // namespace

int main() {
    std::cout << std::setprecision(10) << "backend="
              << (rg::avx2_fma_available() ? "AVX2/FMA" : "scalar")
              << " domains=3 rows/domain=" << rows << " vocab=" << vocabulary
              << " candidates=" << candidates << '\n';
    auto start = Clock::now();
    const auto suite = make_suite();
    std::cout << "setup_s=" << elapsed(start) << std::endl;

    std::array<double, candidates> scales{};
    for (std::size_t i = 0; i < candidates; ++i) scales[i] = alpha_max * i / (candidates - 1);
    start = Clock::now();
    const auto sweep = suite.sweep(scales);
    const double sweep_s = elapsed(start);
    std::cout << "alpha  max_KL  max_JSD  min_Top1  min_Top5  max_PPL  target_shift  decision\n";
    for (const auto& e : sweep) {
        const auto& m = e.summary.worst;
        std::cout << e.alpha << "  " << m.kl << "  " << m.jsd << "  " << m.top1_preserve
                  << "  " << m.top5_overlap << "  " << m.perplexity_ratio << "  "
                  << e.summary.target_shift << "  "
                  << (rg::check(e.summary, bounds).accepted() ? "accept" : "rollback") << '\n';
    }
    // The baseline shortcut visits no vocabulary entries.
    const auto samples = rows * suite.domain_count();
    const double scored = double(samples * (candidates - 1));
    std::cout << "sweep_s=" << sweep_s << " mean_ms/candidate=" << 1000 * sweep_s / candidates
              << " samples/s=" << samples * candidates / sweep_s
              << " nonzero_samples/s=" << scored / sweep_s
              << " million_entries/s=" << scored * vocabulary / sweep_s / 1e6 << std::endl;

    start = Clock::now();
    const auto reference = suite.evaluate(scales[5], rg::Backend::scalar);
    const double scalar_s = elapsed(start);
    double error = 0;
    for (std::size_t i = 0; i < suite.domain_count(); ++i) {
        const auto& a = reference.domains[i].metrics;
        const auto& b = sweep[5].domains[i].metrics;
        error = std::max({error, std::abs(a.kl - b.kl), std::abs(a.jsd - b.jsd)});
    }
    std::cout << "scalar_alpha=" << scales[5] << " scalar_s=" << scalar_s
              << " max_domain_KL_JSD_abs_error=" << error << std::endl;

    start = Clock::now();
    const auto result = rg::SafeScaleFinder(bounds).find(suite, options);
    const double search_s = elapsed(start);
    std::cout << "search_s=" << search_s << " iterations=" << result.iterations
              << " alpha*=" << result.applied_alpha << " upper=" << result.upper_bound
              << " max_KL=" << result.candidate.summary.worst.kl
              << " min_Top1=" << result.candidate.summary.worst.top1_preserve
              << " target_shift=" << result.candidate.summary.target_shift
              << " decision=" << (result.accepted() ? "accept" : "rollback") << '\n';
    return result.accepted() && result.upper_bound - result.applied_alpha <= options.tolerance &&
           error <= 2e-13 ? 0 : 1;
}
