#pragma once

#include "prefill_split/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ps = prefill_split;

namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) check failed  %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)

inline void close(double actual, double expected) {
    CHECK(std::abs(actual - expected) <= 1e-12 * std::max(1.0, std::abs(expected)));
}

inline void same_plan(const ps::Plan& a, const ps::Plan& b) {
    CHECK(a.status == b.status);
    CHECK(std::ranges::equal(a.cpu_set(), b.cpu_set()));
    CHECK(std::ranges::equal(a.gpu_set(), b.gpu_set()));
    CHECK(a.timing.makespan_ticks == b.timing.makespan_ticks);
    CHECK(a.timing.cpu_ticks == b.timing.cpu_ticks);
    CHECK(a.timing.gpu_ticks == b.timing.gpu_ticks);
    CHECK(a.timing.stall_ticks == b.timing.stall_ticks);
    CHECK(a.timing.quantum_ns == b.timing.quantum_ns);
}

inline void partition(const ps::Layer& layer, const ps::Plan& plan) {
    CHECK(plan.status == ps::Status::ok);
    CHECK(plan.cpu_count + plan.gpu_count == layer.costs().size());
    CHECK(std::ranges::is_sorted(plan.cpu_set()));
    CHECK(std::ranges::is_sorted(plan.gpu_set()));
    for (const auto& cost : layer.costs()) {
        const auto id = cost.expert.id;
        CHECK(std::ranges::count(plan.cpu_set(), id) + std::ranges::count(plan.gpu_set(), id) == 1);
    }
    CHECK(plan.timing.makespan_ticks == std::max(plan.timing.cpu_ticks, plan.timing.gpu_ticks));
    ::test::same_plan(layer.evaluate(plan.cpu_set()), plan);
}

} // namespace test
