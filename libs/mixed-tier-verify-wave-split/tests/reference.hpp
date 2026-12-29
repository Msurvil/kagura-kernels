#pragma once

#include "check.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <set>
#include <utility>

namespace test {

// Reconstruct individual edges independently and simulate the physical slots.
inline void verify(Batch batch, std::size_t limit, Algorithm algorithm, const Plan& plan) {
    CHECK(plan.status == Status::ok);
    std::set<std::pair<std::size_t, ExpertId>> missing;
    const std::set<ExpertId> pinned(batch.resident.begin(), batch.resident.end());
    std::set<ExpertId> cold;
    for (std::size_t i = 0; i < batch.routes.size(); ++i) {
        const auto id = batch.routes[i];
        missing.emplace(i / batch.top_k, id);
        if (!pinned.contains(id)) {
            cold.insert(id);
        }
    }
    CHECK(missing.size() == plan.pairs);
    CHECK(cold.size() == plan.cold_experts);
    const auto consume = [&](ExpertId id, TokenMask mask) {
        CHECK(mask != 0);
        for (std::size_t t = 0; t < max_tokens; ++t) {
            if ((mask & (1u << t)) != 0) {
                CHECK(missing.erase({t, id}) == 1);
            }
        }
    };
    std::set<ExpertId> hits;
    for (const auto& hit : plan.resident) {
        CHECK(pinned.contains(hit.expert));
        CHECK(hits.insert(hit.expert).second);
        consume(hit.expert, hit.tokens);
    }

    std::size_t fetches = 0;
    std::map<ExpertId, std::uint32_t> previous;
    for (std::size_t w = 0; w < plan.waves.size(); ++w) {
        const auto& wave = plan.waves[w];
        CHECK(!wave.assignments.empty());
        CHECK(wave.assignments.size() <= limit);
        if (w + 1 < plan.waves.size()) {
            CHECK(wave.assignments.size() == limit);
        }
        std::map<ExpertId, std::uint32_t> next;
        std::set<std::uint32_t> used;
        std::size_t loads = 0;
        for (const auto& a : wave.assignments) {
            CHECK(cold.contains(a.expert));
            consume(a.expert, a.tokens);
            CHECK(a.slot < limit);
            CHECK(used.insert(a.slot).second);
            CHECK(next.emplace(a.expert, a.slot).second);
            CHECK(a.fetch == !previous.contains(a.expert));
            if (a.fetch) {
                ++loads;
            } else {
                CHECK(previous.at(a.expert) == a.slot);
            }
        }
        CHECK(loads == wave.fetches);
        fetches += loads;
        previous.swap(next);
    }

    CHECK(missing.empty());
    CHECK(plan.fetches == fetches);
    CHECK(fetches >= cold.size());
    CHECK(plan.reloads() == fetches - cold.size());
    const auto minimum = cold.size() / limit + (cold.size() % limit != 0);
    CHECK(plan.waves.size() >= minimum);
    if (algorithm != Algorithm::token_order) {
        CHECK(fetches == cold.size());
        CHECK(plan.waves.size() == minimum);
    }
}

}  // namespace test
