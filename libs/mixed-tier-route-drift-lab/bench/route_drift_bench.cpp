#include "route_drift/report.hpp"
#include "route_drift/synthetic.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

namespace {

using namespace route_drift;
using Clock = std::chrono::steady_clock;

constexpr std::size_t tokens = 4096;
constexpr std::size_t experts = 128;
constexpr std::size_t k = 6;
constexpr std::size_t stride = tokens * experts;
constexpr std::size_t iterations = 5;
constexpr std::uint64_t seed = 20261229;

struct Inputs {
    std::vector<float> baseline, quantized;

    Inputs() : baseline(layer_count * stride), quantized(layer_count * stride) {}
};

struct Workspace {
    std::vector<Route> a, b;
    std::vector<Metrics> metrics;
    DriftTracker tracker;
    Backend backend;

    explicit Workspace(Backend selected)
        : a(tokens), b(tokens), metrics(tokens), tracker(tokens, {.backend = selected}),
          backend(selected) {}

    void select(const Inputs& data, std::size_t layer) {
        select_routes(std::span{data.baseline}.subspan(layer * stride, stride), experts, k, a, backend);
        select_routes(std::span{data.quantized}.subspan(layer * stride, stride), experts, k, b, backend);
    }
};

void prepare(Inputs& data, Workspace& work) {
    std::vector<double> last_jaccard(tokens, 1.0);
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
        const auto depth = static_cast<float>(layer);
        Perturbation p{.noise_sigma = 0.02f + 0.0015f * depth,
                       .scale = 0.995f - 0.0025f * depth,
                       .quantization_step = 0.0625f};
        if (layer == 12 || layer == 28) {
            p.outlier = Outlier{7, 3.5f};
        }
        auto baseline = std::span{data.baseline}.subspan(layer * stride, stride);
        auto quantized = std::span{data.quantized}.subspan(layer * stride, stride);
        generate_layer(seed, layer, experts, p, baseline, quantized);

        // A previous flip raises one downstream gate for the same token.
        // The shift is an integral number of quantization steps.
        for (std::size_t t = 0; t < tokens; ++t) {
            if (last_jaccard[t] < 1.0) {
                quantized[t * experts + 31] += 1.5f;
            }
        }
        work.select(data, layer);
        batch_jaccard(work.a, work.b, last_jaccard, work.backend);
    }
}

struct Timing {
    double full_ms;
    double metrics_ms;
};

Timing run(const Inputs& data, Workspace& work) {
    work.tracker.reset();
    Clock::duration metrics{};
    const auto start = Clock::now();
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
        work.select(data, layer);
        const auto selected = Clock::now();
        work.tracker.push_layer(work.a, work.b, work.metrics);
        metrics += Clock::now() - selected;
    }
    using Milliseconds = std::chrono::duration<double, std::milli>;
    return {Milliseconds(Clock::now() - start).count(), Milliseconds(metrics).count()};
}

void print_timing(std::ostream& out, std::string_view name, std::array<double, iterations> times) {
    std::ranges::sort(times);
    const auto median = times[iterations / 2];
    out << name << " | " << median << " ms/pass | " << median / layer_count
        << " ms/layer | " << layer_count * tokens / (1000.0 * median) << " Mtokens/s\n";
}

void print_summary(std::ostream& out, const DriftTracker& tracker) {
    const auto& all = tracker.margins();
    const auto& last = tracker.layers().back();
    out << "Mean Jaccard " << 1.0 - last.cumulative_divergence / layer_count
        << " | cumulative divergence " << last.cumulative_divergence
        << " | flip rate " << all.total().probability().value()
        << " | margin/flip r " << all.correlation().value()
        << " | final amplification " << last.amplification.value() << "x\nSpike layers";
    for (const auto& layer : tracker.layers()) {
        if (layer.spike) {
            out << ' ' << layer.layer;
        }
    }
    out << "\n\n| Margin lower bound | Samples | Flips | Flip probability |\n"
           "| ---: | ---: | ---: | ---: |\n";
    for (std::size_t i = 0; i < all.bins().size(); ++i) {
        const auto bin = all.bins()[i];
        out << "| " << (i == 0 ? 0.0 : margin_edges[i - 1]) << " | " << bin.samples
            << " | " << bin.flips << " | ";
        if (const auto probability = bin.probability()) {
            out << *probability;
        } else {
            out << "n/a";
        }
        out << " |\n";
    }
    out << '\n';
}

} // namespace

int main(int argc, char** argv) {
    bool csv = false;
    auto backend = Backend::automatic;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--scalar") {
            backend = Backend::scalar;
        } else if (option == "--csv") {
            csv = true;
        } else {
            std::cerr << "Usage: route_drift_bench [--scalar] [--csv]\n";
            return 2;
        }
    }
    backend = resolve_backend(backend);
    Inputs data;
    Workspace work(backend);
    prepare(data, work);
    run(data, work);
    std::array<double, iterations> full{}, metrics{};
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto time = run(data, work);
        full[i] = time.full_ms;
        metrics[i] = time.metrics_ms;
    }
    auto& out = csv ? std::cerr : std::cout;
    out << std::fixed << std::setprecision(6)
        << layer_count << " layers x " << tokens << " tokens x " << experts
        << " experts, Top-" << k << ", seed " << seed
        << ", " << (backend == Backend::avx2 ? "AVX2" : "scalar")
        << ", median of " << iterations << " passes\n";
    print_timing(out, "Selection + analysis", full);
    print_timing(out, "Analysis only", metrics);
    print_summary(out, work.tracker);
    if (csv) {
        write_csv(std::cout, work.tracker.layers());
    } else {
        write_markdown(std::cout, work.tracker.layers());
    }
}
