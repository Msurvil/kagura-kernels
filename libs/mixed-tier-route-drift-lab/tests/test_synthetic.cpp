#include "check.hpp"
#include "route_drift/synthetic.hpp"

#include <array>
#include <cmath>
#include <vector>

using namespace route_drift;
using namespace test;

int main() {
    constexpr std::size_t experts = 17;
    constexpr std::size_t rows = 2048;
    std::vector<float> a(rows * experts), b(a.size()), c(a.size()), d(a.size());
    generate_layer(713, 17, experts, {}, a, b);
    check(a == b);
    const Perturbation mixed{0.08f, 0.97f, Outlier{5, 2.5f}, 0.125f};
    generate_layer(713, 17, experts, mixed, c, d);
    check(a == c && b != d);
    for (float value : d) {
        check(std::round(value * 8.0f) == value * 8.0f);
    }
    generate_layer(713, 39, experts, mixed, a, b);
    check(a != c && b != d);
    generate_layer(713, 17, experts, mixed, a, b);
    check(a == c && b == d);
    generate_layer(714, 17, experts, mixed, a, b);
    check(a != c && b != d);

    generate_layer(713, 17, experts, {.noise_sigma = 0.1f}, a, b);
    check(a == c);
    double mean = 0.0;
    double square = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double noise = b[i] - a[i];
        mean += noise;
        square += noise * noise;
    }
    const auto samples = static_cast<double>(a.size());
    near(mean / samples, 0.0, 0.003);
    near(std::sqrt(square / samples), 0.1, 0.003);

    generate_layer(713, 17, experts, {.scale = 2.0f}, a, b);
    std::vector<Route> base(rows), scaled(rows);
    select_routes(a, experts, 6, base);
    select_routes(b, experts, 6, scaled);
    DriftTracker tracker(rows);
    const auto& layer = tracker.push_layer(base, scaled);
    near(layer.mean.jaccard, 1.0);
    near(layer.mean.rbo, 1.0);
    check(layer.mean.gate_l1 > 0.0 && layer.mean.cosine_distance > 0.0);
    check(!layer.margins.correlation());

    generate_layer(713, 17, experts, {.outlier = Outlier{3, 20.0f}}, a, b);
    for (std::size_t i = 0; i < a.size(); ++i) {
        check(b[i] == (i % experts == 3 ? a[i] + 20.0f : a[i]));
    }
    select_routes(b, experts, 6, scaled);
    for (const auto& r : scaled) {
        check(r.ids().front() == 3);
    }
    const auto& shifted = tracker.push_layer(base, scaled);
    check(shifted.spike && shifted.margins.total().flips > rows / 2);
}
