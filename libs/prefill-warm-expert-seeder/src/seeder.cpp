#include "warm_seeder/seeder.hpp"

#include "detail.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>
#include <utility>

namespace warm_seeder {
namespace {

// Keep integer frequencies exact, including above the precision of a double.
template<class Select>
SeedPlan by_score(const Histogram& histogram, Ranking ranking, Select select) {
    switch (ranking) {
    case Ranking::utility:
        return select([&](std::size_t layer) { return histogram.utility(layer); });
    case Ranking::frequency:
        return select([&](std::size_t layer) { return histogram.frequency(layer); });
    }
    throw std::invalid_argument("invalid ranking");
}

std::vector<ExpertId> top_experts(std::span<const ExpertId> eligible,
                                  std::size_t count, auto scores) {
    const auto better = [scores](ExpertId lhs, ExpertId rhs) {
        return scores[lhs] != scores[rhs] ? scores[lhs] > scores[rhs] : lhs < rhs;
    };
    std::vector<ExpertId> row(count);
    std::partial_sort_copy(eligible.begin(), eligible.end(), row.begin(), row.end(), better);
    return row;
}

} // namespace

WarmSeeder::WarmSeeder(std::size_t experts, std::vector<LayerLimits> limits)
    : experts_(experts), limits_(std::move(limits)), eligible_(limits_.size()) {
    detail::cells(limits_.size(), experts_);
    std::vector<unsigned char> pinned(experts_);
    for (std::size_t layer = 0; layer < limits_.size(); ++layer) {
        auto& rule = limits_[layer];
        std::fill(pinned.begin(), pinned.end(), 0);
        for (auto id : rule.pinned) {
            if (id >= experts_ || pinned[id]) {
                throw std::invalid_argument("invalid or duplicate pinned expert");
            }
            pinned[id] = 1;
        }
        const auto available = experts_ - rule.pinned.size();
        rule.max_seeds = std::min(rule.max_seeds, available);
        if (rule.min_seeds > rule.max_seeds) {
            throw std::invalid_argument("layer minimum exceeds available capacity");
        }
        auto& row = eligible_[layer];
        row.reserve(available);
        for (std::size_t id = 0; id < experts_; ++id) {
            if (!pinned[id]) {
                row.push_back(static_cast<ExpertId>(id));
            }
        }
    }
}

void WarmSeeder::check_shape(const Histogram& histogram) const {
    if (histogram.layers() != limits_.size() || histogram.experts() != experts_) {
        throw std::invalid_argument("histogram dimensions do not match the seeder");
    }
}

SeedPlan WarmSeeder::fixed(const Histogram& histogram, std::span<const std::size_t> counts,
                           Ranking ranking) const {
    check_shape(histogram);
    if (counts.size() != limits_.size()) {
        throw std::invalid_argument("expected one seed count per layer");
    }
    for (std::size_t layer = 0; layer < counts.size(); ++layer) {
        if (counts[layer] < limits_[layer].min_seeds || counts[layer] > limits_[layer].max_seeds) {
            throw std::invalid_argument("fixed count outside layer limits");
        }
    }
    return by_score(histogram, ranking, [&](auto scores) {
        SeedPlan plan(limits_.size());
        for (std::size_t layer = 0; layer < plan.size(); ++layer) {
            plan[layer] = top_experts(eligible_[layer], counts[layer], scores(layer));
        }
        return plan;
    });
}

SeedPlan WarmSeeder::global(const Histogram& histogram, std::size_t total_dyn_budget,
                            Ranking ranking) const {
    check_shape(histogram);
    std::vector<std::size_t> counts;
    counts.reserve(limits_.size());
    auto remaining = total_dyn_budget;
    for (const auto& rule : limits_) {
        if (remaining < rule.min_seeds) {
            throw std::invalid_argument("budget cannot satisfy layer minima");
        }
        remaining -= rule.min_seeds;
        counts.push_back(rule.min_seeds);
    }

    return by_score(histogram, ranking, [&](auto scores) {
        SeedPlan plan(limits_.size());
        struct Candidate {
            typename decltype(scores(0))::value_type gain;
            std::size_t layer;
        };
        const auto lower_priority = [](Candidate a, Candidate b) {
            return a.gain != b.gain ? a.gain < b.gain : a.layer > b.layer;
        };
        std::priority_queue<Candidate, std::vector<Candidate>,
                            decltype(lower_priority)> next(lower_priority);
        // Each ranked row has non-increasing gains, so only its next ID competes.
        const auto offer_next = [&](std::size_t layer) {
            if (counts[layer] < plan[layer].size()) {
                const auto id = plan[layer][counts[layer]];
                next.push({scores(layer)[id], layer});
            }
        };
        for (std::size_t layer = 0; layer < plan.size(); ++layer) {
            const auto cap = std::min(limits_[layer].max_seeds, counts[layer] + remaining);
            plan[layer] = top_experts(eligible_[layer], cap, scores(layer));
            offer_next(layer);
        }
        while (remaining && !next.empty()) {
            const auto layer = next.top().layer;
            next.pop();
            ++counts[layer];
            --remaining;
            offer_next(layer);
        }
        for (std::size_t layer = 0; layer < plan.size(); ++layer) {
            plan[layer].resize(counts[layer]);
        }
        return plan;
    });
}

} // namespace warm_seeder
