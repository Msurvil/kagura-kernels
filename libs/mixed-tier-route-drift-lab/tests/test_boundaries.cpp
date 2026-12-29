#include "check.hpp"
#include "route_drift/synthetic.hpp"

#include <array>
#include <limits>

using namespace route_drift;
using namespace test;

int main() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    rejects([] { route({}, {}); });
    rejects([] { route({1, 2}, {1}); });
    rejects([] { route({2, 2}, {1, 3}); });
    rejects([] { route({2}, {-1}); });
    rejects([] { route({0, 1}, {0, 0}); });
    rejects([&] { route({0}, {inf}); });
    rejects([&] { route({0}, {nan}); });
    rejects([] { route({0}, {1}, -1); });
    rejects([&] { route({0}, {1}, nan); });
    rejects([&] { route({0}, {1}, inf); });
    rejects([] {
        const std::array<Expert, max_k + 1> ids{};
        const std::array<double, max_k + 1> gates{};
        (void)Route(ids, gates, 0.0);
    });

    std::array<float, 18> logits{};
    std::array<Route, 2> routes{};
    std::array<double, 2> result{};
    select_routes({}, 9, 6, {});
    batch_margins({}, 9, 6, {});
    batch_jaccard({}, {}, {});
    rejects([&] { select_routes(logits, 0, 0, routes); });
    rejects([&] { select_routes(logits, 9, 0, routes); });
    rejects([&] { select_routes(logits, 9, 9, routes); });
    rejects([&] { batch_margins(logits, 8, 1, result); });
    rejects([&] { batch_margins(logits, 6, 2, result); });
    rejects([&] { batch_margins({}, 40, max_k + 1, {}); });
    rejects([&] { batch_jaccard(routes, routes, result); });
    rejects([&] { batch_jaccard(routes, {}, result); });
    rejects([] { (void)resolve_backend(static_cast<Backend>(42)); });
    for (const auto backend : {Backend::scalar, Backend::automatic}) {
        for (auto invalid : {nan, inf, -inf}) {
            for (std::size_t i = 0; i < logits.size(); ++i) {
                logits[i] = static_cast<float>(invalid);
                rejects([&] { select_routes(logits, 9, 6, routes, backend); });
                rejects([&] { batch_margins(logits, 9, 6, result, backend); });
                logits[i] = 0.0f;
            }
        }
    }

    const auto one = route({0}, {1});
    const auto two = route({0, 1}, {1, 1});
    rejects([&] { (void)compare(one, two); });
    rejects([&] { (void)compare(one, {}); });
    for (auto invalid : {-0.001, 1.01, nan, inf}) {
        rejects([&] { (void)compare(one, one, invalid); });
        rejects([&] { (void)DriftTracker(1, {.persistence = invalid}); });
        rejects([&] { (void)DriftTracker(1, {.spike_threshold = invalid}); });
    }

    rejects([] { (void)DriftTracker(0); });
    DriftTracker tracker(2);
    const std::array good{one, one};
    const std::array mixed{one, two};
    const std::array different{two, two};
    std::array<Metrics, 2> output{};
    rejects([&] { tracker.push_layer({}, good); });
    rejects([&] { tracker.push_layer(good, good, std::span{output}.first(1)); });
    rejects([&] { tracker.push_layer(good, mixed, output); });
    rejects([&] { tracker.push_layer(mixed, mixed, output); });
    check(tracker.layers().empty() && output[0] == Metrics{});
    tracker.push_layer(good, good);
    rejects([&] { tracker.push_layer(different, different); });
    rejects([&] { tracker.push_layer(good, mixed); });
    check(tracker.margins().total().samples == 2 && tracker.layers().size() == 1);
    tracker.reset();
    tracker.push_layer(different, different);

    std::array<float, 18> other{};
    rejects([&] { generate_layer(1, 40, 9, {}, logits, other); });
    rejects([&] { generate_layer(1, 1, 0, {}, logits, other); });
    rejects([&] { generate_layer(1, 1, 9, {}, logits, logits); });
    rejects([&] { generate_layer(1, 1, 9, {}, logits, {}); });
    rejects([&] { generate_layer(1, 1, 9, {.noise_sigma = -0.1f}, logits, other); });
    rejects([&] { generate_layer(1, 1, 9, {.scale = 0.0f}, logits, other); });
    rejects([&] { generate_layer(1, 1, 9, {.outlier = Outlier{9, 1}}, logits, other); });
    rejects([&] { generate_layer(1, 1, 9, {.quantization_step = -1.0f}, logits, other); });
    rejects<std::overflow_error>([&] {
        generate_layer(1, 1, 9, {.scale = std::numeric_limits<float>::max()}, logits, other);
    });
}
