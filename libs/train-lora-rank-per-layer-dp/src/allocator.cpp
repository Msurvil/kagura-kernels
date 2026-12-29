#include "rank_dp/allocator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace rank_dp {
namespace {

using Count = std::uint64_t;
constexpr auto max_count = std::numeric_limits<Count>::max();

Count add(Count a, Count b) {
    if (b > max_count - a) {
        throw std::overflow_error("parameter or byte sum overflow");
    }
    return a + b;
}

Count multiply(Count a, Count b) {
    if (a != 0 && b > max_count / a) {
        throw std::overflow_error("parameter or byte product overflow");
    }
    return a * b;
}

Cost per_rank(const Module& module) {
    if (!module.in_dim || !module.out_dim || !module.bytes_per_parameter) {
        throw std::invalid_argument("dimensions and bytes per parameter must be positive");
    }
    const auto parameters = add(module.in_dim, module.out_dim);
    return {parameters, multiply(parameters, module.bytes_per_parameter)};
}

Count weight(Cost c, Unit unit) {
    switch (unit) {
    case Unit::parameters: return c.parameters;
    case Unit::bytes: return c.bytes;
    }
    throw std::invalid_argument("unknown budget unit");
}

Rank best_affordable(const Errors& errors, Count step, Count limit) {
    Rank best = 0;
    for (std::size_t k = 1; k < ranks.size() && step * ranks[k] <= limit; ++k) {
        if (errors[k] < errors[k - 1]) {
            best = ranks[k];
        }
    }
    return best;
}

} // namespace

Cost cost(const Module& module, Rank rank) {
    if (!std::binary_search(ranks.begin(), ranks.end(), rank)) {
        throw std::invalid_argument("unsupported rank");
    }
    const auto c = per_rank(module);
    return {multiply(c.parameters, rank), multiply(c.bytes, rank)};
}

Allocator::Allocator(std::vector<Module> modules) : modules_(std::move(modules)) {
    per_rank_.reserve(modules_.size());
    double maximum_error = 0;
    for (const auto& module : modules_) {
        const auto& e = module.errors;
        for (std::size_t k = 0; k < e.size(); ++k) {
            if (!std::isfinite(e[k]) || e[k] < 0 || (k && e[k] > e[k - 1])) {
                throw std::invalid_argument("errors must be finite, nonnegative and nonincreasing");
            }
        }
        maximum_error += e.front();
        const auto c = per_rank(module);
        per_rank_.push_back(c);
        total_per_rank_.parameters = add(total_per_rank_.parameters, c.parameters);
        total_per_rank_.bytes = add(total_per_rank_.bytes, c.bytes);
    }
    if (!std::isfinite(maximum_error)) {
        throw std::overflow_error("total residual overflow");
    }
    // Bound every possible partial sum and upgrade before entering a solver.
    multiply(total_per_rank_.parameters, ranks.back());
    multiply(total_per_rank_.bytes, ranks.back());
    heap_.reserve(modules_.size());
    baseline_.ranks.resize(modules_.size());
}

void Allocator::summarize(Allocation& out) const {
    out.cost = {};
    out.error = 0;
    for (std::size_t i = 0; i < modules_.size(); ++i) {
        const auto rank = out.ranks[i];
        const auto k = std::lower_bound(ranks.begin(), ranks.end(), rank) - ranks.begin();
        out.cost.parameters += per_rank_[i].parameters * rank;
        out.cost.bytes += per_rank_[i].bytes * rank;
        out.error += modules_[i].errors[k];
    }
}

void Allocator::uniform(Budget budget, Allocation& out) const {
    const auto step = weight(total_per_rank_, budget.unit);
    Rank best = 0;
    out.error = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < ranks.size() && step * ranks[k] <= budget.limit; ++k) {
        double error = 0;
        for (const auto& module : modules_) {
            error += module.errors[k];
        }
        if (error < out.error) {
            best = ranks[k];
            out.error = error;
        }
    }
    out.ranks.assign(modules_.size(), best);
    out.cost = {total_per_rank_.parameters * best, total_per_rank_.bytes * best};
}

bool Allocator::Upgrade::operator<(const Upgrade& other) const noexcept {
    if (ratio != other.ratio) {
        return ratio < other.ratio;
    }
    return module > other.module;
}

void Allocator::greedy(Budget budget, Allocation& out) {
    uniform(budget, baseline_);
    out.ranks.assign(modules_.size(), 0);
    heap_.clear();
    Count remaining = budget.limit;

    const auto offer = [&](std::size_t i, std::size_t k) {
        if (k == ranks.size()) {
            return;
        }
        const auto& e = modules_[i].errors;
        const auto delta = weight(per_rank_[i], budget.unit) * (ranks[k] - ranks[k - 1]);
        const double gain = e[k - 1] - e[k];
        if (delta <= remaining && gain > 0) {
            heap_.push_back({gain / static_cast<double>(delta), i, k, delta});
            std::push_heap(heap_.begin(), heap_.end());
        }
    };
    for (std::size_t i = 0; i < modules_.size(); ++i) {
        offer(i, 1);
    }
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end());
        const auto top = heap_.back();
        heap_.pop_back();
        if (top.weight <= remaining) {
            remaining -= top.weight;
            out.ranks[top.module] = ranks[top.choice];
            offer(top.module, top.choice + 1);
        }
    }
    summarize(out);
    // An indivisible upgrade can strand budget and lose to uniform.
    if (baseline_.error < out.error ||
        (baseline_.error == out.error &&
         weight(baseline_.cost, budget.unit) < weight(out.cost, budget.unit))) {
        out = baseline_;
    }
}

Allocator::Grid Allocator::grid(Budget budget) const {
    if (weight(total_per_rank_, budget.unit) * ranks.back() <= budget.limit) {
        return {0, 0};
    }
    Count quantum = 0, independent_cost = 0;
    for (std::size_t i = 0; i < modules_.size(); ++i) {
        const auto step = weight(per_rank_[i], budget.unit);
        const auto rank = best_affordable(modules_[i].errors, step, budget.limit);
        if (rank) {
            independent_cost += step * rank;
            quantum = std::gcd(quantum, step * ranks[1]);
        }
    }
    // No trade-off is needed when every individual minimum fits together.
    if (independent_cost <= budget.limit) {
        return {0, 0};
    }
    const auto capacity = budget.limit / quantum;
    if (capacity >= previous_.max_size() ||
        capacity >= trace_.max_size() / modules_.size()) {
        throw std::length_error("DP grid too large");
    }
    return {quantum, static_cast<std::size_t>(capacity) + 1};
}

void Allocator::resize_dp(Grid g) {
    if (g.quantum != 0) {
        previous_.resize(g.width);
        current_.resize(g.width);
        trace_.resize(modules_.size() * g.width);
    }
}

void Allocator::prepare_exact(Budget budget) {
    resize_dp(grid(budget));
}

void Allocator::exact(Budget budget, Allocation& out) {
    const auto g = grid(budget);
    out.ranks.resize(modules_.size());
    if (!g.quantum) {
        for (std::size_t i = 0; i < modules_.size(); ++i) {
            const auto step = weight(per_rank_[i], budget.unit);
            out.ranks[i] = best_affordable(modules_[i].errors, step, budget.limit);
        }
        summarize(out);
        return;
    }
    resize_dp(g);
    constexpr double infinity = std::numeric_limits<double>::infinity();
    previous_[0] = 0;
    std::size_t active = 1;
    for (std::size_t i = 0; i < modules_.size(); ++i) {
        std::fill(current_.begin(), current_.end(), infinity);
        auto* row = trace_.data() + i * g.width;
        const auto step = weight(per_rank_[i], budget.unit);
        const auto& errors = modules_[i].errors;
        std::size_t next_active = active;
        // Both rows index exact spend. Ascending choices and strict
        // comparisons prefer the lower rank for this module on ties.
        for (std::size_t k = 0; k < ranks.size(); ++k) {
            const auto w = step * ranks[k];
            if (w > budget.limit) {
                break;
            }
            // Equal-error choices are dominated by the preceding cheaper rank.
            if (k && errors[k] == errors[k - 1]) {
                continue;
            }
            const auto shift = static_cast<std::size_t>(w / g.quantum);
            next_active = std::min(g.width, active + shift);
            for (std::size_t b = shift; b < next_active; ++b) {
                const double value = previous_[b - shift] + errors[k];
                if (value < current_[b]) {
                    current_[b] = value;
                    row[b] = static_cast<std::uint8_t>(k);
                }
            }
        }
        active = next_active;
        previous_.swap(current_);
    }
    auto b = static_cast<std::size_t>(
        std::min_element(previous_.begin(), previous_.end()) - previous_.begin());
    for (std::size_t i = modules_.size(); i-- > 0;) {
        const auto rank = ranks[trace_[i * g.width + b]];
        out.ranks[i] = rank;
        b -= static_cast<std::size_t>(weight(per_rank_[i], budget.unit) * rank / g.quantum);
    }
    summarize(out);
}

} // namespace rank_dp
