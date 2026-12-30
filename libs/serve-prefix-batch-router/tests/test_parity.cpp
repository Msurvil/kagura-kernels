#include "support.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <random>
#include <tuple>
#include <vector>

namespace pr = prefix_router;
namespace test {

using Prompt = std::vector<pr::Token>;
struct Job {
    pr::RequestId id;
    Prompt tokens;
    pr::Milliseconds arrival;
    std::uint8_t tier;
};

bool starts(const Prompt& tokens, const Prompt& prefix) {
    return tokens.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), tokens.begin());
}

// Independent scan oracle. Store whole prefix strings and recompute demand,
// scores, preferred group and eviction candidates directly from live jobs.
struct Model {
    pr::Config cfg;
    std::vector<Job> waiting, active;
    std::map<Prompt, std::uint64_t> cache;
    Prompt focus;
    std::uint64_t ticks{}, evictions{};

    std::uint32_t demand(const Prompt& prefix) const {
        std::uint32_t n = 0;
        for (const auto& j : waiting) n += test::starts(j.tokens, prefix);
        for (const auto& j : active) n += test::starts(j.tokens, prefix);
        return n;
    }

    pr::Score inspect(const Job& job, pr::Milliseconds now) const {
        pr::Score s{0, 0, now - job.arrival, job.tier, 0};
        Prompt prefix;
        for (auto token : job.tokens) {
            prefix.push_back(token);
            const auto users = demand(prefix);
            if (users > 1 || cache.contains(prefix)) ++s.shared_prefix_tokens;
            if (cache.contains(prefix)) {
                ++s.resident_prefix_tokens;
                s.kv_eviction_risk = cfg.max_requests + 1 - users;
            }
        }
        return s;
    }

    void trim() {
        auto victim = cache.end();
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            const auto next = std::next(it);
            if (next != cache.end() && test::starts(next->first, it->first)) continue;
            if (victim == cache.end() ||
                std::pair{demand(it->first), it->second} <
                std::pair{demand(victim->first), victim->second}) {
                victim = it;
            }
        }
        CHECK(victim != cache.end());
        cache.erase(victim);
        ++evictions;
    }

    pr::Dispatch take(pr::Milliseconds now, std::size_t remaining) {
        const auto fair = cfg.policy == pr::Policy::PrefixAwareFair;
        const auto urgent = fair && now - waiting.front().arrival >=
                                      cfg.max_wait_ms - remaining * cfg.dispatch_interval_ms;
        auto best = waiting.begin();
        auto rank = [&](const Job& job) {
            const auto s = inspect(job, now);
            const auto hot = s.resident_prefix_tokens;
            const auto match = fair && !hot ? s.shared_prefix_tokens : hot;
            const bool same = fair && test::starts(job.tokens, focus);
            // A continued group uses age and tier within that prefix.
            const bool group = same && !focus.empty();
            return std::tuple{same, !group && hot > 0, group ? 0u : match,
                              group || !fair ? 0u : s.kv_eviction_risk,
                              fair ? s.wait_age_ms : 0, fair ? s.priority_tier : 0};
        };
        if (!urgent && cfg.policy != pr::Policy::FCFS) {
            for (auto it = waiting.begin(); it != waiting.end(); ++it) {
                if (rank(*it) > rank(*best)) best = it;
            }
        }
        const auto score = inspect(*best, now);
        active.push_back(*best);
        waiting.erase(best);
        const auto& chosen = active.back();
        ++ticks;
        focus.clear();
        Prompt prefix;
        for (auto token : chosen.tokens) {
            prefix.push_back(token);
            if (prefix.size() > cfg.kv_capacity_tokens) break;
            cache[prefix] = ticks;
            if (cache.size() > cfg.kv_capacity_tokens) trim();
            if (!cache.contains(prefix)) break;
            for (const auto& job : waiting) {
                if (test::starts(job.tokens, prefix)) focus = prefix;
            }
        }
        const auto length = static_cast<std::uint32_t>(chosen.tokens.size());
        return {chosen.id, score, length - score.resident_prefix_tokens, urgent};
    }
};

pr::Statistics replay(pr::Policy policy, std::uint32_t capacity) {
    pr::Config cfg{policy, 12, 9, capacity, 17, 1, 1};
    pr::PrefixBatchRouter router(cfg);
    Model model{cfg, {}, {}, {}, {}};
    std::mt19937 rng(717);
    std::array<bool, 601> seen{};
    pr::RequestId id = 0;
    for (pr::Milliseconds now = 0; id < 600 || router.waiting() || router.active(); ++now) {
        if (!model.active.empty()) {
            const auto index = rng() % model.active.size();
            test::done(router, model.active[index].id);
            model.active.erase(model.active.begin() + static_cast<std::ptrdiff_t>(index));
        }
        const auto incoming = rng() % 6;
        for (unsigned i = 0; i < incoming && id < 600 &&
             model.waiting.size() + model.active.size() < cfg.max_requests; ++i) {
            Prompt tokens(rng() % 10);
            for (auto& token : tokens) token = static_cast<pr::Token>(rng() % 3);
            const auto tier = static_cast<std::uint8_t>(rng() % 4);
            model.waiting.push_back({++id, tokens, now, tier});
            CHECK(router.enqueue({id, tokens, tier}, now) == pr::Status::ok);
        }
        for (const auto& job : model.waiting) {
            pr::Score actual;
            CHECK(router.score(job.id, now, actual));
            CHECK(model.inspect(job, now) == actual);
            CHECK(router.cached_prefix(job.tokens) == actual.resident_prefix_tokens);
        }
        std::array<pr::Dispatch, 3> batch{};
        const auto width = 1 + rng() % batch.size();
        const auto result = router.dispatch(now, std::span{batch}.first(width));
        CHECK(result.status == pr::Status::ok);
        CHECK(result.count == std::min(width, model.waiting.size()));
        const auto remaining = model.waiting.size() - result.count;
        for (std::size_t i = 0; i < result.count; ++i) {
            CHECK(batch[i] == model.take(now, remaining));
            CHECK(batch[i].id < seen.size() && !seen[batch[i].id]);
            seen[batch[i].id] = true;
        }
        CHECK(router.waiting() == model.waiting.size() && router.active() == model.active.size());
        CHECK(router.resident_tokens() == model.cache.size());
        CHECK(router.statistics().evicted_tokens == model.evictions);
    }
    for (std::size_t i = 1; i < seen.size(); ++i) CHECK(seen[i]);
    CHECK(router.statistics().completed == 600);
    return router.statistics();
}
} // namespace test

int main() {
    for (const auto policy : {pr::Policy::FCFS, pr::Policy::LPM, pr::Policy::PrefixAwareFair}) {
        for (const auto capacity : {0u, 1u, 8u, 31u}) {
            const auto first = test::replay(policy, capacity);
            CHECK(first == test::replay(policy, capacity));
        }
    }
    return 0;
}
