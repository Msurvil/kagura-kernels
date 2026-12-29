#include "check.hpp"
#include "wave_split/latency.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <random>

using namespace test;

// Independent event clocks for one transfer engine and one compute stream.
static double simulate(const Plan& plan, Costs c) {
    double wall = 0;
    for (const auto& g : plan.resident) {
        wall += std::popcount(g.tokens) * c.compute_ns_per_pair;
    }
    double start = 0;
    for (const auto& wave : plan.waves) {
        double dma = start;
        for (const auto& a : wave.assignments) {
            if (!a.fetch) {
                wall += std::popcount(a.tokens) * c.compute_ns_per_pair;
            }
        }
        for (const auto& a : wave.assignments) {
            if (a.fetch) {
                dma += static_cast<double>(c.bytes_per_expert) / c.bandwidth_gb_s;
                wall = (std::max)(wall, dma) + std::popcount(a.tokens) * c.compute_ns_per_pair;
            }
        }
        wall += c.launch_ns;
        start = wall;
    }
    return wall;
}

static bool close(double x, double y) {
    return std::abs(x - y) < 1e-10 * (1 + std::abs(y));
}

int main() {
    Planner planner;
    Planner another;
    const ExpertId routes[]{9, 1, 2, 3,  9, 1, 4, 3};
    const ExpertId hot[]{9};
    const Batch batch{routes, 2, 4, hot};
    const auto first = planner.split(batch, 2, Algorithm::frequency);
    const auto second = another.split({routes, 2, 4, routes}, 1);
    Costs c{100, 10, 10, 4, 1};
    const auto layer = estimate_layer(first, c);
    CHECK(layer.has_value());
    CHECK(layer->fetch_bytes == 400);
    CHECK(layer->transfer_ns == 40);
    CHECK(layer->launch_ns == 20);
    CHECK(layer->compute_ns == 32);
    CHECK(layer->hidden_ns == 20);
    CHECK(layer->total_ns == 72);
    const Plan layers[]{first, second, first};
    const auto round = estimate_round(layers, c);
    CHECK(round.has_value());
    CHECK(round->total_ns == 72 + 32 + 72);
    CHECK(round->fetch_bytes == 800);
    CHECK(estimate_round({}, c)->total_ns == 0);
    c.overlap = 0.5;
    CHECK(estimate_layer(first, c)->total_ns == 82);
    c.overlap = 0;
    CHECK(estimate_layer(first, c)->total_ns == 92);
    CHECK(!estimate_layer(Plan{Status::invalid_shape}, c));
    CHECK(!estimate_layer(first, Costs{100, 0}));
    CHECK(!estimate_layer(first, Costs{100, -1}));
    CHECK(!estimate_layer(first, Costs{100, 10, -1}));
    CHECK(!estimate_layer(first, Costs{100, 10, 10, -1}));
    CHECK(!estimate_layer(first, Costs{100, 10, 10, 4, 1.1}));
    CHECK(!estimate_layer(first, Costs{100, 10, 10, 4, -0.1}));
    CHECK(!estimate_layer(first, Costs{100, std::numeric_limits<double>::quiet_NaN()}));
    CHECK(!estimate_layer(first, Costs{100, 10, std::numeric_limits<double>::infinity()}));
    CHECK(!estimate_layer(first, Costs{100, 10, 10, (std::numeric_limits<double>::max)()}));
    constexpr auto max_bytes = (std::numeric_limits<std::uint64_t>::max)();
    CHECK(!estimate_layer(first, Costs{max_bytes}));
    CHECK(!estimate_round(layers, Costs{max_bytes / 5}));

    c = {3257, 28.7, 151.4, 46.3, 1};
    std::mt19937 rng(429u);
    std::array<ExpertId, 128> data;
    for (std::size_t m = 1; m <= 8; ++m) {
        for (std::size_t limit = 12; limit <= 32; ++limit) {
            for (auto& id : data) {
                id = static_cast<ExpertId>(rng() % 104);
            }
            const Batch input{std::span(data).first(16 * m), m, 16, hot};
            for (const auto algorithm : algorithms) {
                const auto p = planner.split(input, limit, algorithm);
                const auto model = estimate_layer(p, c);
                CHECK(model.has_value());
                CHECK(model->fetch_bytes == p.fetches * c.bytes_per_expert);
                CHECK(close(model->total_ns, simulate(p, c)));
                CHECK(model->hidden_ns <= model->compute_ns + 1e-8);
                CHECK(model->hidden_ns <= model->transfer_ns + 1e-8);
            }
        }
    }
}
