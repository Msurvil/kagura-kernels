#pragma once

#include "prefix_router/prefix_batch_router.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace simulation {
namespace pr = prefix_router;

struct Sample {
    pr::Milliseconds arrival;
    pr::Milliseconds decode_ms;
    std::uint8_t tier;
    std::vector<pr::Token> tokens;
};

struct Report {
    pr::Statistics stats;
    pr::Milliseconds p50_ms;
    pr::Milliseconds p99_ms;
    double saved_percent;
    double hit_percent;
};

inline Report run(std::span<const Sample> trace, pr::PrefixBatchRouter& router,
                  std::uint32_t width, std::uint32_t tokens_per_ms) {
    if (trace.empty() || !width || !tokens_per_ms) {
        throw std::invalid_argument("simulation requires work, a batch and a prefill rate");
    }
    std::vector<pr::Dispatch> batch(width);
    std::vector<pr::Milliseconds> ttft(trace.size());
    using Finish = std::pair<pr::Milliseconds, pr::RequestId>;
    std::priority_queue<Finish, std::vector<Finish>, std::greater<>> finishes;
    auto release = [&](pr::Milliseconds now) {
        while (!finishes.empty() && finishes.top().first <= now) {
            if (router.complete(finishes.top().second) != pr::Status::ok) {
                throw std::logic_error("bad completion");
            }
            finishes.pop();
        }
    };

    std::size_t next = 0;
    pr::Milliseconds now = 0;
    while (next < trace.size() || router.waiting()) {
        if (!router.waiting()) now = std::max(now, trace[next].arrival);
        while (next < trace.size() && trace[next].arrival <= now) {
            const auto& job = trace[next];
            release(job.arrival);
            if (router.enqueue({next, job.tokens, job.tier}, job.arrival) != pr::Status::ok) {
                throw std::logic_error("admission failed");
            }
            ++next;
        }
        release(now);
        const auto result = router.dispatch(now, batch);
        if (result.status != pr::Status::ok || !result.count) {
            throw std::logic_error("dispatch failed");
        }
        const auto issued = std::span{batch}.first(result.count);
        std::uint64_t misses = 0;
        for (const auto& item : issued) misses += item.prefill_tokens;
        // Ordered prefill shares KV within the batch. The first decode step
        // releases all first tokens together one millisecond after prefill.
        now += 1 + (misses + tokens_per_ms - 1) / tokens_per_ms;
        for (const auto& item : issued) {
            const auto id = static_cast<std::size_t>(item.id);
            if (id >= trace.size() || ttft[id]) throw std::logic_error("unexpected dispatch");
            ttft[id] = now - trace[id].arrival;
            finishes.emplace(now + trace[id].decode_ms, id);
        }
    }
    while (!finishes.empty()) release(finishes.top().first);
    const auto& s = router.statistics();
    if (s.admitted != trace.size() || s.dispatched != s.admitted || s.completed != s.admitted ||
        router.active() || router.waiting()) {
        throw std::logic_error("incomplete simulation");
    }
    std::sort(ttft.begin(), ttft.end());
    const auto percentile = [&](std::size_t p) {
        return ttft[(p * ttft.size() + 99) / 100 - 1];
    };
    const auto percent = [](std::uint64_t part, std::uint64_t total) {
        return total ? 100.0 * static_cast<double>(part) / static_cast<double>(total) : 0.0;
    };
    return {s, percentile(50), percentile(99), percent(s.reused_tokens, s.prompt_tokens),
            percent(s.requests_with_hits, s.dispatched)};
}

} // namespace simulation
