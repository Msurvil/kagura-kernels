#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <random>

namespace {

constexpr std::size_t width = 37;
using Bins = std::array<entropy_probe::Count, width>;

// Deliberately use direct probability sums, all pairs for Gini, and a
// two-pass regression to check the production algorithms independently.
void check_reference(Bins bins, const entropy_probe::LayerStats& stats) {
    const double total = std::accumulate(bins.begin(), bins.end(), 0.0);
    const double mean = total / width;
    double entropy = 0, variance = 0, gaps = 0;
    for (auto count : bins) {
        const double value = static_cast<double>(count);
        const double probability = value / total;
        if (count) {
            entropy -= probability * std::log(probability);
        }
        variance += (value - mean) * (value - mean) / width;
        for (auto other : bins) {
            gaps += std::abs(value - static_cast<double>(other));
        }
    }
    CHECK(test::close(stats.entropy, entropy));
    CHECK(test::close(stats.normalized_entropy, entropy / std::log(width)));
    CHECK(test::close(stats.effective_experts, std::exp(entropy)));
    CHECK(test::close(stats.normalized_perplexity, std::exp(entropy) / width));
    CHECK(test::close(stats.cv, std::sqrt(variance) / mean));
    CHECK(test::close(stats.gini, gaps / (2 * width * total)));
    std::sort(bins.begin(), bins.end(), std::greater<>{});
    CHECK(test::close(stats.top1_share, static_cast<double>(bins[0]) / total));
    const double top_mass = std::accumulate(bins.begin(), bins.begin() + 4, 0.0);
    CHECK(test::close(stats.top10pct_share, top_mass / total));
    const auto end = std::find(bins.begin(), bins.end(), 0);
    const auto active = static_cast<std::size_t>(end - bins.begin());
    CHECK(stats.dead_count == width - active);
    std::array<double, width> x{}, y{};
    double mx = 0, my = 0;
    for (std::size_t i = 0; i < active; ++i) {
        x[i] = std::log(i + 1);
        y[i] = std::log(static_cast<double>(bins[i]) / total);
        mx += x[i] / static_cast<double>(active);
        my += y[i] / static_cast<double>(active);
    }
    double covariance = 0, sx = 0, sy = 0;
    for (std::size_t i = 0; i < active; ++i) {
        covariance += (x[i] - mx) * (y[i] - my);
        sx += (x[i] - mx) * (x[i] - mx);
        sy += (y[i] - my) * (y[i] - my);
    }
    CHECK(stats.zipf && stats.zipf->r_squared);
    CHECK(test::close(stats.zipf->alpha, -covariance / sx));
    CHECK(test::close(*stats.zipf->r_squared, covariance * covariance / (sx * sy)));
}

} // namespace

int main() {
    constexpr std::size_t layers = 8;
    entropy_probe::Probe streaming(layers, width, true);
    entropy_probe::Probe batched(layers, width, true);
    entropy_probe::Analyzer analyzer(width);
    std::mt19937 rng(12345);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        Bins combined{};
        for (auto phase : {entropy_probe::Phase::prefill, entropy_probe::Phase::decode}) {
            Bins bins{};
            for (int event = 0; event < 1000; ++event) {
                const auto expert = rng() % (width - layer * 4);
                const auto weight = 1 + rng() % 7;
                CHECK(streaming.record(layer, expert, phase, weight));
                bins[expert] += weight;
                combined[expert] += weight;
            }
            CHECK(batched.add_histogram(layer, bins, phase));
            CHECK(std::ranges::equal(streaming.counts(layer, phase), bins));
            ::check_reference(bins, analyzer.analyze(streaming, layer, phase).value());
        }
        ::check_reference(combined, analyzer.analyze(batched, layer).value());
        for (auto phase : {entropy_probe::Phase::all, entropy_probe::Phase::prefill,
                           entropy_probe::Phase::decode}) {
            const auto shift = entropy_probe::compare(streaming, batched, layer, phase).value();
            CHECK(shift.total_variation == 0.0 && shift.kl_divergence == 0.0);
            const auto a = analyzer.analyze(streaming, layer, phase).value();
            const auto b = analyzer.analyze(batched, layer, phase).value();
            CHECK(a.total == b.total && a.entropy == b.entropy && a.gini == b.gini);
            CHECK(a.cv == b.cv && a.zipf->alpha == b.zipf->alpha);
        }
    }
}
