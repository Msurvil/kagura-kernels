#include "knapsack.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace mem_plan::detail {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

long double priced(const Option& o, long double vram, long double disk) {
    return o.cost + vram * o.vram + disk * o.disk;
}

} // namespace

void Knapsack::reset(Bytes vram, Bytes disk, bool disk_constrained) {
    vram_ = vram;
    disk_ = disk;
    constrained_ = disk_constrained;
    groups_.clear();
    options_.clear();
    candidates_.clear();
}

void Knapsack::add(Option option) {
    if (option.vram <= vram_ && option.disk <= disk_) {
        candidates_.push_back({option.vram, option.disk, option.cost, 0, options_.size()});
        options_.push_back(option);
    }
}

// Sort by VRAM. A prefix minimum over all smaller disk usages now tests
// dominance in both dimensions. Without a disk constraint this is one scalar.
std::size_t Knapsack::pareto() {
    std::sort(candidates_.begin(), candidates_.end(), [this](const State& a, const State& b) {
        if (!constrained_)
            return std::tie(a.vram, a.cost, a.disk, a.option, a.previous)
                 < std::tie(b.vram, b.cost, b.disk, b.option, b.previous);
        return std::tie(a.vram, a.disk, a.cost, a.option, a.previous)
             < std::tie(b.vram, b.disk, b.cost, b.option, b.previous);
    });
    if (constrained_) {
        keys_.clear();
        for (const State& s : candidates_) keys_.push_back(s.disk);
        std::sort(keys_.begin(), keys_.end());
        keys_.erase(std::unique(keys_.begin(), keys_.end()), keys_.end());
        tree_.assign(keys_.size() + 1, infinity);
    }
    std::size_t count = 0;
    double lowest = infinity;
    for (const State& s : candidates_) {
        if (constrained_) {
            auto index = static_cast<std::size_t>(
                std::lower_bound(keys_.begin(), keys_.end(), s.disk) - keys_.begin()) + 1;
            lowest = infinity;
            for (auto i = index; i; i &= i - 1) lowest = std::min(lowest, tree_[i]);
            if (s.cost >= lowest) continue;
            for (auto i = index; i < tree_.size(); i += i & (~i + 1))
                tree_[i] = std::min(tree_[i], s.cost);
        } else {
            if (s.cost >= lowest) continue;
            lowest = s.cost;
        }
        candidates_[count++] = s;
    }
    return count;
}

bool Knapsack::finish_group() {
    const std::size_t count = pareto();
    if (!count) return false;
    const std::size_t begin = groups_.empty() ? 0 : groups_.back().end;
    // Candidate order need not match generation order. Reuse the space after
    // the original options until the compacted range can be moved into place.
    const auto old_end = options_.size();
    for (std::size_t i = 0; i < count; ++i)
        options_.push_back(options_[candidates_[i].option]);
    for (std::size_t i = 0; i < count; ++i) options_[begin + i] = options_[old_end + i];
    options_.resize(begin + count);
    candidates_.clear();

    const auto& first = options_[begin];
    // Ignoring disk dominance can eliminate the joint minimum. Its disk
    // coordinate is irrelevant whenever the full FP8 image fits.
    groups_.push_back({begin, begin + count, first.vram, constrained_ ? first.disk : 0});
    return true;
}

// Maximize a separable dual bound by coordinate bisection. Even if a price
// search stops at a jump or a coordinate plateau the DP remains exact.
Knapsack::Prices Knapsack::relax() {
    path_.resize(groups_.size());
    trial_.resize(groups_.size());
    double incumbent = infinity;
    long double best = -1;
    Prices result;
    auto evaluate = [&](Prices prices) {
        Bytes vram = 0, disk = 0;
        double cost = 0;
        long double dual = 0;
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            const auto& group = groups_[g];
            auto pick = group.begin;
            long double value = priced(options_[pick], prices.vram, prices.disk);
            for (auto j = group.begin + 1; j < group.end; ++j) {
                const auto score = priced(options_[j], prices.vram, prices.disk);
                if (score < value) {
                    pick = j;
                    value = score;
                }
            }
            trial_[g] = pick;
            dual += value;
            vram += options_[pick].vram;
            disk += options_[pick].disk;
            cost += options_[pick].cost;
        }
        dual -= prices.vram * vram_ + prices.disk * disk_;
        if (dual > best) {
            best = dual;
            result = prices;
        }
        if (vram <= vram_ && disk <= disk_ && cost < incumbent) {
            incumbent = cost;
            path_ = trial_;
        }
        return std::pair{vram, disk};
    };
    double baseline = 0;
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        path_[g] = groups_[g].begin;
        baseline += options_[path_[g]].cost;
    }
    if (!std::isfinite(baseline)) throw std::overflow_error("baseline cost");
    incumbent = baseline;
    Prices p;
    const auto [v, d] = evaluate(p);
    if (v <= vram_ && d <= disk_) return p;
    for (int pass = 0; pass < (constrained_ ? 3 : 1); ++pass) {
        for (int axis = 0; axis < (constrained_ ? 2 : 1); ++axis) {
            auto& price = axis ? p.disk : p.vram;
            auto over = [&] {
                const auto [used_v, used_d] = evaluate(p);
                return axis ? used_d > disk_ : used_v > vram_;
            };
            price = 0;
            if (!over()) continue;
            long double lo = 0, hi = baseline + 1.L;
            for (int i = 0; i < 80; ++i) {
                price = (lo + hi) / 2;
                if (price == lo || price == hi) break;
                if (over()) lo = price;
                else hi = price;
            }
            price = hi;
            over();
        }
    }
    return result;
}

double Knapsack::optimize(double cutoff) {
    const Prices p = relax();
    // Recover slack left by a price jump. Each replacement preserves both
    // constraints. This only sharpens the upper bound used by the exact pass.
    Bytes free_v = vram_, free_d = disk_;
    for (auto i : path_) {
        free_v -= options_[i].vram;
        free_d -= options_[i].disk;
    }
    double incumbent = 0;
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        auto& pick = path_[g];
        free_v += options_[pick].vram;
        free_d += options_[pick].disk;
        for (auto i = groups_[g].begin; i < groups_[g].end; ++i) {
            const auto& o = options_[i];
            if (o.vram <= free_v && o.disk <= free_d && o.cost < options_[pick].cost) pick = i;
        }
        free_v -= options_[pick].vram;
        free_d -= options_[pick].disk;
        incumbent += options_[pick].cost;
    }
    incumbent = std::min(incumbent, cutoff);
    if (p.vram == 0 && p.disk == 0) {
        // A zero dual price alone is not a certificate at an infeasible jump.
        double independent = 0;
        for (const auto& group : groups_) {
            double value = infinity;
            for (auto i = group.begin; i < group.end; ++i) value = std::min(value, options_[i].cost);
            independent += value;
        }
        if (incumbent <= independent) return incumbent;
    }

    Bytes remaining_v = 0, remaining_d = 0;
    long double suffix = 0;
    for (auto i = groups_.size(); i-- > 0;) {
        Group& group = groups_[i];
        remaining_v += group.min_vram;
        remaining_d += group.min_disk;
        long double minimum = infinity;
        for (auto j = group.begin; j < group.end; ++j)
            minimum = std::min(minimum, priced(options_[j], p.vram, p.disk));
        group.bound = suffix;
        suffix += minimum;
    }
    // Leave room for summation/cancellation error at the pruning boundary.
    const long double tolerance = 32.L * std::numeric_limits<double>::epsilon()
        * (groups_.size() + 1) * (1.L + incumbent + suffix + p.vram * vram_ + p.disk * disk_);
    const long double gap = incumbent + tolerance - suffix + p.vram * vram_ + p.disk * disk_;
    if (gap < 0) return incumbent;
    trace_.clear();
    trace_.push_back({0, 0, 0, 0, 0});
    std::size_t begin = 0;
    for (const auto& group : groups_) {
        remaining_v -= group.min_vram;
        remaining_d -= group.min_disk;
        // Spending more than the entire primal-dual gap in just this group
        // cannot improve the incumbent, even with optimal remaining choices.
        const long double limit = suffix - group.bound + gap;
        suffix = group.bound;
        eligible_.clear();
        for (auto j = group.begin; j < group.end; ++j)
            if (priced(options_[j], p.vram, p.disk) <= limit) eligible_.push_back(j);
        candidates_.clear();
        for (auto i = begin; i < trace_.size(); ++i) {
            const State& prev = trace_[i];
            for (auto j : eligible_) {
                const Option& o = options_[j];
                const Bytes v = prev.vram + o.vram;
                if (v > vram_ - remaining_v) break;
                const Bytes d = prev.disk + o.disk;
                if (d > disk_ - remaining_d) continue;
                const double cost = prev.cost + o.cost;
                const auto bound = cost + group.bound - p.vram * (vram_ - v) - p.disk * (disk_ - d);
                if (bound <= incumbent + tolerance)
                    candidates_.push_back({v, d, cost, i, j});
            }
        }
        begin = trace_.size();
        const auto count = pareto();
        for (std::size_t i = 0; i < count; ++i) trace_.push_back(candidates_[i]);
        if (!count) return incumbent;
    }
    for (auto i = begin; i < trace_.size(); ++i) {
        if (trace_[i].cost >= incumbent) continue;
        incumbent = trace_[i].cost;
        auto index = i;
        for (auto g = groups_.size(); g-- > 0;) {
            path_[g] = trace_[index].option;
            index = trace_[index].previous;
        }
    }
    return incumbent;
}

} // namespace mem_plan::detail
