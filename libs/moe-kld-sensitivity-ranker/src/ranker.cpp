// SPDX-License-Identifier: MIT
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace moe_kld {
namespace detail {

Model::Model(const Problem& problem, Weights w) : p(problem), weights(w) {
    const auto layers = p.frequencies.size();
    if (layers == 0 || p.delta_kld.size() != layers || p.frequencies.front().empty()) {
        throw std::invalid_argument("expected nonempty routing rows and one sensitivity per layer");
    }
    experts = p.frequencies.front().size();
    if (p.bytes_lo == 0 || p.bytes_hi < p.bytes_lo || p.min_dyn > experts) {
        throw std::invalid_argument("require bytes_hi >= bytes_lo > 0 and min_dyn <= E");
    }
    if (p.min_dyn > p.vram_budget_bytes / p.bytes_lo / layers) {
        throw std::invalid_argument("VRAM budget cannot cover min_dyn in every layer");
    }
    free_bytes = p.vram_budget_bytes - p.bytes_lo * p.min_dyn * layers;
    if (!std::isfinite(w.w_qual) || w.w_qual < 0 ||
        !std::isfinite(w.w_speed) || w.w_speed < 0) {
        throw std::invalid_argument("weights must be finite and nonnegative");
    }

    Real total_sensitivity = 0;
    prefix.reserve(layers);
    for (std::size_t l = 0; l < layers; ++l) {
        const auto& row = p.frequencies[l];
        if (row.size() != experts || !(row.front() > 0) ||
            !std::isfinite(p.delta_kld[l]) || p.delta_kld[l] < 0) {
            throw std::invalid_argument("invalid row size, routing mass or sensitivity");
        }
        total_sensitivity += p.delta_kld[l];
        auto& sums = prefix.emplace_back(experts + 1, 0);
        for (std::size_t r = 0; r < experts; ++r) {
            if (!std::isfinite(row[r]) || row[r] < 0 || (r && row[r] > row[r - 1])) {
                throw std::invalid_argument("frequencies must be finite, nonnegative and sorted descending");
            }
            sums[r + 1] = sums[r] + static_cast<Real>(row[r]) / row.front();
        }
        const Real total = sums.back();
        for (auto& v : sums) {
            v /= total;
        }
    }
    const Real max_utility = w.w_qual * total_sensitivity + static_cast<Real>(layers) * w.w_speed;
    if (total_sensitivity > std::numeric_limits<double>::max() ||
        !std::isfinite(max_utility) || max_utility > std::numeric_limits<double>::max()) {
        throw std::overflow_error("aggregate KLD or utility exceeds double range");
    }
}

Allocation Model::report(const std::vector<Slots>& slots) const {
    Allocation out{};
    out.layers.reserve(slots.size());
    Real quality = 0, hits = 0, utility = 0;
    for (std::size_t l = 0; l < slots.size(); ++l) {
        const auto [hi, lo] = slots[l];
        const Real saved = p.delta_kld[l] * prefix[l][hi];
        const Real hit = prefix[l][hi + lo];
        out.layers.push_back({hi, lo, static_cast<double>(saved), static_cast<double>(hit)});
        out.bytes_used += hi * p.bytes_hi + lo * p.bytes_lo;
        quality += saved;
        hits += hit;
        utility += score(l, slots[l]).utility;
    }
    out.expected_kld_saved = static_cast<double>(quality);
    out.mean_vram_hit = static_cast<double>(hits / slots.size());
    out.utility = static_cast<double>(utility);
    return out;
}

} // namespace detail

namespace {
using namespace detail;

Slots uniform_pair(const Model& m) {
    if (m.weights.w_qual == 0 && m.weights.w_speed == 0) {
        return {0, m.p.min_dyn};
    }
    const auto& p = m.p;
    const auto layers = m.prefix.size();
    const auto per_layer = m.free_bytes / layers;
    const auto n = m.experts - p.min_dyn;
    Score best{-1, 0};
    Bytes best_cost = 0;
    Slots result{0, p.min_dyn};
    // For fixed hi, more lo can only improve coverage.
    for (std::size_t hi = 0; hi <= std::min<Bytes>(n, per_layer / p.bytes_hi); ++hi) {
        const auto extra = std::min<Bytes>(n - hi, (per_layer - hi * p.bytes_hi) / p.bytes_lo);
        const Slots pair{hi, p.min_dyn + static_cast<std::size_t>(extra)};
        Score score;
        for (std::size_t l = 0; l < layers; ++l) {
            score = score + m.score(l, pair);
        }
        const Bytes cost = hi * p.bytes_hi + extra * p.bytes_lo;
        if (score > best || (score == best && cost < best_cost)) {
            result = pair;
            best = score;
            best_cost = cost;
        }
    }
    return result;
}

struct Move {
    Real density;
    std::size_t layer;
    std::size_t occupied;
    bool high;

    bool operator<(const Move& rhs) const {
        if (density != rhs.density) {
            return density < rhs.density;
        }
        if (layer != rhs.layer) {
            return layer > rhs.layer;
        }
        return high && !rhs.high; // Prefer low slots on equal densities.
    }
};

} // namespace

Allocation solve_uniform(const Problem& p, Weights w) {
    const Model m(p, w);
    return m.report(std::vector<Slots>(m.prefix.size(), uniform_pair(m)));
}

Allocation solve_greedy_marginal(const Problem& p, Weights w) {
    const Model m(p, w);
    const auto layers = m.prefix.size();
    std::vector<Slots> slots(layers, {0, p.min_dyn});
    std::priority_queue<Move> queue;
    Bytes remaining = m.free_bytes;
    const auto enqueue = [&](std::size_t l) {
        const auto [hi, lo] = slots[l];
        const auto used = hi + lo;
        if (used == m.experts) {
            return;
        }
        const auto& mass = m.prefix[l];
        const Real speed = w.w_speed * (mass[used + 1] - mass[used]);
        const Real quality = static_cast<Real>(w.w_qual) * p.delta_kld[l] *
                             (mass[hi + 1] - mass[hi]);
        if (speed > 0 && p.bytes_lo <= remaining) {
            queue.push({speed / p.bytes_lo, l, used, false});
        }
        if (quality > 0 && p.bytes_hi <= remaining) {
            queue.push({(speed + quality) / p.bytes_hi, l, used, true});
        }
    };
    for (std::size_t l = 0; l < layers; ++l) {
        enqueue(l);
    }
    while (!queue.empty()) {
        const Move move = queue.top();
        queue.pop();
        auto& [hi, lo] = slots[move.layer];
        const auto cost = move.high ? p.bytes_hi : p.bytes_lo;
        if (move.occupied != hi + lo || cost > remaining) {
            continue; // The other move for this layer may have changed its coverage.
        }
        ++(move.high ? hi : lo);
        remaining -= cost;
        enqueue(move.layer);
    }

    // Indivisible slots can strand budget. Keep the stronger feasible candidate.
    const Slots uniform = uniform_pair(m);
    Score baseline, greedy;
    for (std::size_t l = 0; l < layers; ++l) {
        baseline = baseline + m.score(l, uniform);
        greedy = greedy + m.score(l, slots[l]);
    }
    if (baseline > greedy) {
        for (std::size_t l = 0; l < layers; ++l) {
            slots[l] = p.delta_kld[l] == 0 ? Slots{0, uniform.lo + uniform.hi} : uniform;
        }
    }
    return m.report(slots);
}

std::vector<ParetoPoint> sweep_pareto_frontier(const Problem& p, std::span<const Weights> weights) {
    std::vector<ParetoPoint> points;
    for (const auto w : weights) {
        if (w.w_qual == 0 && w.w_speed == 0) {
            throw std::invalid_argument("a Pareto direction needs at least one positive weight");
        }
        points.push_back({w, solve_exact_dp(p, w)});
    }
    std::stable_sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
        if (a.allocation.expected_kld_saved != b.allocation.expected_kld_saved) {
            return a.allocation.expected_kld_saved > b.allocation.expected_kld_saved;
        }
        return a.allocation.mean_vram_hit > b.allocation.mean_vram_hit;
    });
    std::vector<ParetoPoint> frontier;
    for (auto& point : points) {
        if (frontier.empty() || point.allocation.mean_vram_hit >
                                frontier.back().allocation.mean_vram_hit) {
            frontier.push_back(std::move(point));
        }
    }
    std::reverse(frontier.begin(), frontier.end());
    return frontier;
}

void write_slot_csv(std::ostream& out, const Problem& p, const Allocation& allocation) {
    constexpr double mib = 1024.0 * 1024.0;
    std::ostringstream csv;
    csv.imbue(std::locale::classic());
    csv << "layer,k_hi,k_lo,hi_vram_mb,lo_vram_mb,expected_kld_saved,vram_hit_pct\n"
        << std::setprecision(12);
    for (std::size_t l = 0; l < allocation.layers.size(); ++l) {
        const auto& row = allocation.layers[l];
        csv << l << ',' << row.k_hi << ',' << row.k_lo << ','
            << static_cast<double>(row.k_hi * p.bytes_hi) / mib << ','
            << static_cast<double>(row.k_lo * p.bytes_lo) / mib << ','
            << row.expected_kld_saved << ',' << row.vram_hit * 100 << '\n';
    }
    out << csv.str();
}

} // namespace moe_kld
