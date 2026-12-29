#include "check.hpp"
#include "route_drift/tracker.hpp"

#include <array>
#include <limits>

using namespace route_drift;
using namespace test;

int main() {
    const std::array base{route({0}, {1}, 0.0), route({0}, {1}, 0.01),
                          route({0}, {1}, 0.25), route({0}, {1}, 0.5)};
    auto changed = base;
    changed[0] = route({1}, {1}, 12.0);
    DriftTracker tracker(4, {.spike_threshold = 0.5});
    std::array<Metrics, 4> tokens;
    const auto& first = tracker.push_layer(base, changed, tokens);
    check(first.layer == 0 && !first.spike && !first.cascade_gap());
    near(first.mean.jaccard, 0.75);
    near(first.mean.recall, 0.75);
    near(first.mean.top1, 0.75);
    near(first.mean.weighted_jaccard, 0.75);
    near(first.mean.rbo, 0.75);
    near(first.mean.gate_l1, 0.5);
    near(first.mean.cosine_distance, 0.25);
    near(first.divergence, 0.25);
    near(first.cumulative_divergence, 0.25);
    near(first.amplification.value(), 1.0);
    near(first.margins.total().probability().value(), 0.25);
    near(first.margins.mean_margin(), 0.19);
    const double ss = 0.19 * 0.19 + 0.18 * 0.18 + 0.06 * 0.06 + 0.31 * 0.31;
    near(first.margins.correlation().value(), -0.19 / std::sqrt(0.75 * ss));
    const auto bins = first.margins.bins();
    near(bins[0].probability().value(), 1.0);
    check(bins[1].samples == 1 && !bins[2].probability() && !bins[3].probability());
    check(bins[4].samples == 1 && bins[5].samples == 1);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        check(tokens[i] == compare(base[i], changed[i]));
    }

    changed[1] = changed[2] = changed[0];
    const auto& second = tracker.push_layer(base, changed);
    check(second.spike);
    near(second.delta, 0.5);
    near(second.amplification.value(), 3.0);
    near(second.cumulative_divergence, 1.0);
    near(second.ever_flip_rate, 0.75);
    near(second.after_flip.probability().value(), 1.0);
    near(second.after_stable.probability().value(), 2.0 / 3);
    near(second.cascade_gap().value(), 1.0 / 3);

    changed[3] = changed[0];
    changed[0] = changed[1] = changed[2] = base[0];
    const auto& third = tracker.push_layer(base, changed);
    check(!third.spike);
    near(third.delta, -0.5);
    near(third.cascade_gap().value(), -1.0);
    near(third.ever_flip_rate, 1.0);
    for (std::size_t i = 3; i < layer_count; ++i) {
        tracker.push_layer(base, changed);
    }
    check(tracker.layers().size() == 40 && tracker.layers().back().layer == 39);
    near(tracker.layers().back().cumulative_divergence, 10.5);
    near(tracker.layers().back().cascade_gap().value(), 1.0);
    check(tracker.histories()[0].flips == 2);
    check(tracker.histories()[3].flips == 38);
    near(tracker.histories()[3].cumulative_divergence, 38.0);
    check(tracker.margins().total().samples == 160 && tracker.margins().total().flips == 42);
    near(tracker.margins().mean_margin(), 0.19);
    near(tracker.margins().correlation().value(),
         (38 * 0.5 + 0.01 + 0.25 - 42 * 0.19) / std::sqrt(40 * ss * 42 * 118 / 160));
    rejects<std::out_of_range>([&] { tracker.push_layer(base, base); });

    tracker.reset();
    check(tracker.layers().empty() && tracker.histories()[3].flips == 0);
    check(!tracker.margins().total().probability() && !tracker.margins().correlation());
    const auto& clean = tracker.push_layer(base, base);
    check(!clean.amplification && !clean.margins.correlation());
    check(!tracker.push_layer(base, changed).amplification);

    const std::array original{route({1, 2}, {2, 1})};
    const std::array reordered{route({2, 1}, {2, 1})};
    DriftTracker ranking(1, {.persistence = 0.25, .spike_threshold = 0.0});
    ranking.push_layer(original, original);
    const auto& same_set = ranking.push_layer(original, reordered);
    near(same_set.mean.rbo, 0.25);
    check(!same_set.spike && same_set.margins.total().flips == 0);

    const auto maximum = std::numeric_limits<double>::max();
    const std::array extreme{route({0}, {1}, 0.0), route({0}, {1}, maximum)};
    const std::array perturbed{route({1}, {1}), extreme[1]};
    DriftTracker robust(2);
    const auto& stats = robust.push_layer(extreme, perturbed).margins;
    near(stats.correlation().value(), -1.0);
    near(stats.mean_margin(), maximum / 2.0);
}
