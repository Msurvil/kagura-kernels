#pragma once

#include "moe/planner.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + " line " + std::to_string(__LINE__) + " failed " + #expr); } while (false)

template<class Exception, class Function>
void throws(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception was not raised");
}

inline void near(double actual, double expected, double eps = 1e-12) {
    CHECK(std::abs(actual - expected) <= eps);
}

using namespace moe;
using enum Precision;
using enum Tier;

inline Problem fixture() {
    Problem problem;
    problem.precisions = {{{6, 0}, {4, 0.25}, {2, 1}}};
    problem.layers = {{2, {3, 1}}, {0.5, {1, 1, 2}}};
    problem.fast_budget = 18;
    problem.host_budget = 10;
    problem.min_dyn_slots = 1;
    return problem;
}

inline Plan example_plan() {
    return {{{P_high, FastTier}, {P_mid, HostTier}, {P_low, HostTier},
             {P_low, HostTier}, {P_low, HostTier}}};
}

inline void check_budgets(const Problem& p, const Plan& plan) {
    Bytes fast = p.min_dyn_slots * p.layers.size() * p.precisions[0].bytes;
    Bytes host = 0;
    const auto metrics = evaluate(p, plan);
    CHECK(metrics.reserve_bytes == fast);
    for (const auto a : plan.assignments) {
        (a.tier == FastTier ? fast : host) += p.precisions[static_cast<int>(a.precision)].bytes;
    }
    CHECK(fast <= p.fast_budget && host <= p.host_budget);
    CHECK(fast == metrics.fast_tier_bytes && host == metrics.host_tier_bytes);
    near(metrics.fast_hit_rate + metrics.latency, 1);
}
