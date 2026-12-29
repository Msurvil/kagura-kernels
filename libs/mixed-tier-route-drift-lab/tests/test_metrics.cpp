#include "check.hpp"
#include "route_drift/metrics.hpp"

#include <array>
#include <cmath>
#include <limits>

using namespace route_drift;
using namespace test;

int main() {
    const auto a = route({8, 3, 1}, {5, 3, 2});
    const auto b = route({3, 8, 4}, {6, 3, 1});
    const auto m = compare(a, b, 0.8);
    near(m.jaccard, 0.5);
    near(m.recall, 2.0 / 3);
    near(m.top1, 0.0);
    near(m.weighted_jaccard, 0.6 / 1.4);
    near(m.gate_l1, 0.8);
    near(m.cosine_distance, 1.0 - 0.33 / std::sqrt(0.38 * 0.46));
    near(m.rbo, 0.2 * 0.8 + 0.64 * 2.0 / 3);
    near(compare(a, b, 0.0).rbo, m.top1);
    near(compare(a, b, 1.0).rbo, m.recall);
    const auto reversed = compare(b, a, 0.8);
    near(reversed.rbo, m.rbo);
    near(reversed.cosine_distance, m.cosine_distance);
    near(reversed.gate_l1, m.gate_l1);

    const Metrics identical{1, 1, 1, 1, 1, 0, 0};
    check(compare(a, a) == identical);
    const auto weights_only = compare(a, route({8, 3, 1}, {8, 1, 1}));
    near(weights_only.jaccard, 1.0);
    near(weights_only.rbo, 1.0);
    near(weights_only.weighted_jaccard, 0.7 / 1.3);
    near(weights_only.gate_l1, 0.6);
    const auto permuted = compare(a, route({1, 3, 8}, {2, 3, 5}), 0.5);
    near(permuted.jaccard, 1.0);
    near(permuted.rbo, 0.375);
    near(permuted.top1, 0.0);
    near(permuted.weighted_jaccard, 1.0);
    near(permuted.gate_l1, 0.0);
    near(permuted.cosine_distance, 0.0);

    const auto disjoint = compare(a, route({6, 5, 2}, {1, 1, 1}));
    near(disjoint.jaccard, 0.0);
    near(disjoint.rbo, 0.0);
    near(disjoint.recall, 0.0);
    near(disjoint.top1, 0.0);
    near(disjoint.weighted_jaccard, 0.0);
    near(disjoint.cosine_distance, 1.0);
    near(disjoint.gate_l1, 2.0);

    const auto high = std::numeric_limits<Expert>::max();
    const auto singleton = route({high}, {1});
    check(compare(singleton, singleton) == identical);
    near(compare(singleton, route({0}, {1})).jaccard, 0.0);
    const auto sparse = compare(route({high, 0}, {0, 1}), route({high, 9}, {0, 1}));
    near(sparse.top1, 1.0);
    near(sparse.jaccard, 1.0 / 3);
    near(sparse.weighted_jaccard, 0.0);
    near(sparse.gate_l1, 2.0);
}
