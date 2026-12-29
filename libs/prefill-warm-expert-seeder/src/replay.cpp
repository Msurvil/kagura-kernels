#include "warm_seeder/replay.hpp"

#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace warm_seeder {
namespace {

class LayerCache {
public:
    LayerCache(std::size_t experts, const LayerLimits& limits, std::size_t capacity,
               std::span<const ExpertId> seeds)
        : capacity_(capacity), state_(experts, State::unseen) {
        order_.reserve(capacity);
        for (auto id : limits.pinned) {
            state_[id] = State::pinned;
        }
        order_.assign(seeds.begin(), seeds.end());
    }

    void access(ExpertId id, ReplayStats& stats) {
        if (state_[id] == State::pinned) {
            return;
        }
        auto it = std::find(order_.begin(), order_.end(), id);
        if (it == order_.end()) {
            ++stats.misses;
            if (state_[id] == State::unseen) {
                ++stats.cold_misses;
            }
            if (capacity_ > 0) {
                if (order_.size() == capacity_) {
                    order_.back() = id;
                } else {
                    order_.push_back(id);
                }
                it = std::prev(order_.end());
            }
        }
        state_[id] = State::seen;
        if (capacity_ > 0) {
            std::rotate(order_.begin(), it, std::next(it));
        }
    }

private:
    enum class State : unsigned char { unseen, seen, pinned };
    std::size_t capacity_;
    std::vector<State> state_;
    std::vector<ExpertId> order_; // Most recently used first.
};

ReplayStats simulate(const WarmSeeder& seeder, std::span<const std::size_t> counts,
                     const SeedPlan& seeds, DecodeTrace trace, SteadyState steady) {
    std::vector<LayerCache> caches;
    caches.reserve(counts.size());
    for (std::size_t layer = 0; layer < counts.size(); ++layer) {
        caches.emplace_back(seeder.experts(), seeder.limits()[layer], counts[layer],
                            seeds[layer]);
    }

    ReplayStats result;
    const auto stride = trace.top_k * counts.size();
    result.requests = trace.ids.size();
    result.steps = result.requests / stride;
    std::size_t run = 0;
    std::size_t offset = 0;
    for (std::size_t step = 0; step < result.steps; ++step) {
        const auto before = result.misses;
        for (auto& cache : caches) {
            for (auto id : trace.ids.subspan(offset, trace.top_k)) {
                cache.access(id, result);
            }
            offset += trace.top_k;
        }
        const auto misses = result.misses - before;
        result.misses_by_step[step] = misses;
        const double rate = static_cast<double>(stride - misses) / static_cast<double>(stride);
        run = rate >= steady.min_hit_rate ? run + 1 : 0;
        if (run == steady.consecutive_steps && !result.steps_to_steady) {
            result.steps_to_steady = step + 1 - run;
        }
    }
    return result;
}

} // namespace

double ReplayStats::hit_rate() const noexcept {
    return requests == 0 ? 0 : static_cast<double>(requests - misses) /
                                static_cast<double>(requests);
}

ReplayResult replay(const WarmSeeder& seeder, const Histogram& histogram,
                    const SeedPlan& weighted, DecodeTrace trace, SteadyState steady) {
    if (weighted.empty() || weighted.size() != seeder.limits().size() || trace.top_k == 0 ||
        trace.top_k > seeder.experts() || !std::isfinite(steady.min_hit_rate) ||
        steady.min_hit_rate < 0 || steady.min_hit_rate > 1 || !steady.consecutive_steps) {
        throw std::invalid_argument("invalid replay parameters");
    }
    const auto stride = weighted.size() * trace.top_k;
    if (trace.ids.size() % stride != 0) {
        throw std::invalid_argument("incomplete decode step");
    }
    const auto steps = std::min(replay_horizon, trace.ids.size() / stride);
    trace.ids = trace.ids.first(steps * stride);
    std::vector<unsigned char> scratch(seeder.experts());
    for (std::size_t offset = 0; offset < trace.ids.size(); offset += trace.top_k) {
        if (!detail::unique_ids(trace.ids.subspan(offset, trace.top_k), scratch)) {
            throw std::invalid_argument("invalid decode route");
        }
    }

    std::vector<std::size_t> counts;
    counts.reserve(weighted.size());
    for (std::size_t layer = 0; layer < weighted.size(); ++layer) {
        const auto& row = weighted[layer];
        for (auto id : seeder.limits()[layer].pinned) {
            scratch[id] = 1;
        }
        if (!detail::unique_ids(row, scratch)) {
            throw std::invalid_argument("out-of-range, pinned or duplicate dynamic seed");
        }
        for (auto id : seeder.limits()[layer].pinned) {
            scratch[id] = 0;
        }
        counts.push_back(row.size());
    }
    const auto frequency = seeder.fixed(histogram, counts, Ranking::frequency);
    const SeedPlan empty(weighted.size());
    return {simulate(seeder, counts, empty, trace, steady),
            simulate(seeder, counts, frequency, trace, steady),
            simulate(seeder, counts, weighted, trace, steady)};
}

} // namespace warm_seeder
