#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace mxfp4 {
namespace {

bool nonnegative(double x) {
    return std::isfinite(x) && x >= 0;
}

void validate(const Candidate& c) {
    if (!nonnegative(c.p) || c.p > 1 || !nonnegative(c.delta_kld) || !c.delta_bytes) {
        throw std::invalid_argument("invalid probability, distortion or upgrade cost");
    }
    if (c.variance && !nonnegative(*c.variance)) {
        throw std::invalid_argument("invalid variance");
    }
    if (c.confidence) {
        const auto [lo, hi] = *c.confidence;
        if (!nonnegative(lo) || !nonnegative(hi) || lo > c.delta_kld || c.delta_kld > hi) {
            throw std::invalid_argument("confidence interval must contain the measured improvement");
        }
    }
}

} // namespace

UpgradeSelector::Impl::Impl(std::span<const Candidate> input, std::span<const LayerLimit> limits,
                            std::size_t max_bytes)
    : items(input.begin(), input.end()), layer_of(items.size()), cheapest(items.size()),
      order(items.size()), estimates(items.size()), ranks(items.size()), picked(items.size()),
      baseline(items.size()), max_dp_bytes(max_bytes) {
    keys.reserve(items.size());
    std::sort(items.begin(), items.end(), [](const Candidate& a, const Candidate& b) {
        return a.key() < b.key();
    });
    std::vector<LayerLimit> bounds(limits.begin(), limits.end());
    std::sort(bounds.begin(), bounds.end(), [](LayerLimit a, LayerLimit b) {
        return a.layer < b.layer;
    });
    std::iota(cheapest.begin(), cheapest.end(), std::size_t{0});
    std::size_t next_limit = 0;
    constexpr auto max_cost = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t begin = 0; begin < items.size();) {
        const auto id = items[begin].layer;
        std::size_t end = begin;
        while (end < items.size() && items[end].layer == id) {
            const auto& c = items[end];
            validate(c);
            if (end > begin && items[end - 1].key() == c.key()) {
                throw std::invalid_argument("duplicate expert");
            }
            unit = std::gcd(unit, c.delta_bytes);
            total_cost += std::min(max_cost - total_cost, c.delta_bytes);
            layer_of[end++] = layers.size();
        }
        LayerLimit limit{id};
        if (next_limit < bounds.size() && bounds[next_limit].layer == id) {
            limit = bounds[next_limit++];
        }
        const auto cap = std::min(limit.max_promoted, end - begin);
        if (limit.min_promoted > cap) {
            throw std::invalid_argument("layer floor exceeds capacity");
        }
        Layer layer{begin, end, limit.min_promoted, cap, bit_rows, count_rows};
        if (layer.floor) {
            auto by_cost = std::span(cheapest).subspan(begin, end - begin);
            std::sort(by_cost.begin(), by_cost.end(), [&](std::size_t a, std::size_t b) {
                const auto ca = items[a].delta_bytes, cb = items[b].delta_bytes;
                return ca != cb ? ca < cb : a < b;
            });
            for (auto i : by_cost.first(layer.floor)) {
                if (items[i].delta_bytes > max_cost - floor_cost) {
                    throw std::invalid_argument("layer floors exceed any byte budget");
                }
                floor_cost += items[i].delta_bytes;
            }
        }
        if (layer.transitions() > (std::numeric_limits<std::size_t>::max() - bit_rows) / (end - begin)) {
            throw std::length_error("too many layer transitions");
        }
        bit_rows += (end - begin) * layer.transitions();
        count_rows += layer.last_count() != 0;
        value_rows = std::max(value_rows, layer.last_count() + 1);
        layers.push_back(layer);
        begin = end;
    }
    if (next_limit != bounds.size()) {
        throw std::invalid_argument("duplicate or unknown layer limit");
    }
}

void UpgradeSelector::Impl::set_estimate(std::size_t i, double p, double delta) {
    if (!nonnegative(delta)) {
        throw std::overflow_error("perturbed distortion out of range");
    }
    estimates[i] = {p, delta, p * delta};
}

void UpgradeSelector::Impl::reset_estimates() {
    for (std::size_t i = 0; i < items.size(); ++i) {
        set_estimate(i, items[i].p, items[i].delta_kld);
    }
}

void UpgradeSelector::Impl::rank_and_fill(Strategy strategy, std::uint64_t budget) {
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto [p, delta, gain] = estimates[i];
        ranks[i] = strategy == Strategy::routing ? p :
                   strategy == Strategy::kld ? delta :
                   gain / static_cast<double>(items[i].delta_bytes);
    }
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return ranks[a] != ranks[b] ? ranks[a] > ranks[b] : a < b;
    });

    // Reserve the cheapest feasible completion. A ranked decision can either
    // lock a reservation or replace the most expensive unlocked one.
    constexpr unsigned char reserved = 1, locked = 2;
    for (auto& layer : layers) {
        layer.picked = layer.floor;
        layer.reserve_end = layer.begin + layer.floor;
        for (auto j = layer.begin; j < layer.reserve_end; ++j) {
            picked[cheapest[j]] = reserved;
        }
    }
    auto remaining = budget - floor_cost;
    for (auto i : order) {
        auto& layer = layers[layer_of[i]];
        if (picked[i] == reserved) {
            picked[i] = locked;
            continue;
        }
        while (layer.reserve_end > layer.begin &&
               picked[cheapest[layer.reserve_end - 1]] != reserved) {
            --layer.reserve_end;
        }
        auto cost = items[i].delta_bytes;
        if (layer.reserve_end > layer.begin) {
            const auto old = cheapest[layer.reserve_end - 1];
            cost -= items[old].delta_bytes;
            if (cost > remaining) continue;
            picked[old] = 0;
            --layer.reserve_end;
        } else {
            if (layer.picked == layer.cap || cost > remaining) continue;
            ++layer.picked;
        }
        picked[i] = locked;
        remaining -= cost;
    }
}

void UpgradeSelector::Impl::solve(Strategy strategy, std::uint64_t budget) {
    if (budget < floor_cost) throw std::invalid_argument("budget cannot satisfy layer floors");
    std::fill(picked.begin(), picked.end(), 0);
    switch (strategy) {
    case Strategy::routing:
    case Strategy::kld:
    case Strategy::gradient:
        rank_and_fill(strategy, budget);
        break;
    case Strategy::exact:
        if (budget && bit_rows) exact(std::min(budget, total_cost));
        break;
    default:
        throw std::invalid_argument("unknown strategy");
    }
}

double UpgradeSelector::Impl::score(std::span<const unsigned char> mask) const {
    double total = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (mask[i]) total += estimates[i].gain;
    }
    if (!std::isfinite(total)) throw std::overflow_error("distortion sum out of range");
    return total;
}

UpgradeSelector::UpgradeSelector(std::span<const Candidate> candidates,
                                 std::span<const LayerLimit> limits, std::size_t max_dp_bytes)
    : impl_(std::make_unique<Impl>(candidates, limits, max_dp_bytes)) {}
UpgradeSelector::~UpgradeSelector() = default;
UpgradeSelector::UpgradeSelector(UpgradeSelector&&) noexcept = default;
UpgradeSelector& UpgradeSelector::operator=(UpgradeSelector&&) noexcept = default;

void UpgradeSelector::prepare_exact(std::uint64_t budget) {
    impl_->prepare(std::min(budget, impl_->total_cost));
}

Selection UpgradeSelector::select(Strategy strategy, std::uint64_t budget) {
    auto& s = *impl_;
    s.reset_estimates();
    s.solve(strategy, budget);
    s.keys.clear();
    std::uint64_t bytes = 0;
    for (std::size_t i = 0; i < s.items.size(); ++i) {
        if (s.picked[i]) {
            bytes += s.items[i].delta_bytes;
            s.keys.push_back(s.items[i].key());
        }
    }
    return {s.keys, bytes, s.score(s.picked)};
}

std::array<Comparison, strategies.size()> UpgradeSelector::compare(std::uint64_t budget) {
    std::array<Comparison, strategies.size()> results{};
    for (std::size_t i = 0; i < strategies.size(); ++i) {
        const auto plan = select(strategies[i], budget);
        results[i] = {strategies[i], plan.promoted.size(), plan.bytes, plan.kl_reduction,
                      plan.kl_per_gib()};
    }
    return results;
}

} // namespace mxfp4
