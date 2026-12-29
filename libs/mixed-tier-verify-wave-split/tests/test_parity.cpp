#include "check.hpp"

#include <algorithm>
#include <bit>
#include <limits>

using namespace test;

static void compare(const Plan& a, const Plan& b) {
    CHECK(a.status == Status::ok && b.status == Status::ok);
    CHECK(a.pairs == b.pairs);
    CHECK(a.fetches == b.fetches);
    CHECK(a.cold_experts == b.cold_experts);
    CHECK(a.resident.size() == b.resident.size());
    for (std::size_t i = 0; i < a.resident.size(); ++i) {
        CHECK(a.resident[i].expert == b.resident[i].expert);
        CHECK(a.resident[i].tokens == b.resident[i].tokens);
    }
    CHECK(a.waves.size() == b.waves.size());
    for (std::size_t w = 0; w < a.waves.size(); ++w) {
        const auto l = a.waves[w];
        const auto r = b.waves[w];
        CHECK(l.fetches == r.fetches);
        CHECK(l.assignments.size() == r.assignments.size());
        for (std::size_t i = 0; i < l.assignments.size(); ++i) {
            const auto x = l.assignments[i];
            const auto y = r.assignments[i];
            CHECK(x.expert == y.expert);
            CHECK(x.tokens == y.tokens);
            CHECK(x.fetch == y.fetch);
            CHECK(x.slot == y.slot);
        }
    }
}

// Find the optimum among all contiguous partitions of a deduplicated trace.
static int sequential_minimum(const Batch& batch, int limit) {
    std::array<ExpertId, 6> trace{};
    std::size_t n = 0;
    for (std::size_t i = 0; i < batch.routes.size(); i += 2) {
        trace[n++] = batch.routes[i];
        if (batch.routes[i + 1] != batch.routes[i]) {
            trace[n++] = batch.routes[i + 1];
        }
    }
    std::array<int, 7> dp{};
    for (std::size_t i = 1; i <= n; ++i) {
        dp[i] = (std::numeric_limits<int>::max)();
        unsigned seen = 0;
        for (auto j = i; j > 0; --j) {
            seen |= 1u << trace[j - 1];
            if (std::popcount(seen) <= limit) {
                dp[i] = (std::min)(dp[i], 1 + dp[j - 1]);
            }
        }
    }
    return dp[n];
}

int main() {
    Planner planner;
    Planner<2> compact;
    std::array<ExpertId, 6> routes;
    const ExpertId pinned[]{1, 1, 100};
    const ExpertId reordered[]{100, 1};
    for (unsigned code = 0; code < 729; ++code) {
        auto value = code;
        for (auto& id : routes) {
            id = value % 3;
            value /= 3;
        }
        const Batch batch{routes, 3, 2};
        for (int cap = 1; cap <= 3; ++cap) {
            const auto scan = planner.split(batch, cap, Algorithm::token_order);
            CHECK(static_cast<int>(scan.waves.size()) == sequential_minimum(batch, cap));
            for (const auto algorithm : algorithms) {
                compare(planner.split(batch, cap, algorithm), compact.split(batch, cap, algorithm));
                // Interleave other plans, then change only the representation of the hit set.
                const auto first = planner.split({routes, 3, 2, pinned}, cap, algorithm);
                const auto second = compact.split({routes, 3, 2, reordered}, cap, algorithm);
                compare(first, second);
            }
        }
    }
}
