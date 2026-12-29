#include "check.hpp"

#include <array>
#include <numeric>
#include <random>
#include <vector>

using namespace mxfp4;

namespace {

constexpr std::size_t n = 10;
using Model = std::array<Candidate, n>;
using Limits = std::array<LayerLimit, 3>;

struct Subset {
    unsigned mask = 0;
    std::uint64_t cost = 0;
    double gain = 0;
};

std::vector<Subset> enumerate(const Model& model, const Limits& limits) {
    std::vector<Subset> sets;
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        std::array<std::size_t, 3> counts{};
        Subset set{mask};
        for (std::size_t i = 0; i < n; ++i) {
            if (!(mask & (1u << i))) continue;
            const auto& c = model[i];
            ++counts[c.layer];
            set.cost += c.delta_bytes;
            set.gain += c.p * c.delta_kld;
        }
        bool valid = true;
        for (auto limit : limits) {
            const auto count = counts[limit.layer];
            valid &= count >= limit.min_promoted && count <= limit.max_promoted;
        }
        if (valid) sets.push_back(set);
    }
    return sets;
}

// First feasible subset in lexicographic order of inclusion by rank.
unsigned rank_key(unsigned mask, const Model& model, Strategy strategy) {
    std::array<std::size_t, n> order{};
    std::iota(order.begin(), order.end(), std::size_t{0});
    auto metric = [&](const Candidate& c) {
        if (strategy == Strategy::routing) return c.p;
        if (strategy == Strategy::kld) return c.delta_kld;
        return c.p * c.delta_kld / static_cast<double>(c.delta_bytes);
    };
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
        return metric(model[i]) > metric(model[j]);
    });
    unsigned key = 0;
    for (auto i : order) key = key * 2 + ((mask >> i) & 1u);
    return key;
}

void verify(Model model, const Limits& limits, std::uint64_t scale) {
    auto feasible = enumerate(model, limits);
    std::sort(feasible.begin(), feasible.end(), [](Subset a, Subset b) { return a.cost < b.cost; });
    auto shuffled = model;
    std::reverse(shuffled.begin(), shuffled.end());
    UpgradeSelector solver(shuffled, limits);
    solver.prepare_exact(220 * scale);
    for (std::uint64_t b : {200, 7, 64, 115, 90, 1, 180, 40}) {
        const auto budget = b * scale;
        for (auto method : strategies) {
            if (feasible.front().cost > budget) {
                CHECK(test::throws([&] { (void)solver.select(method, budget); }));
                continue;
            }
            auto plan = solver.select(method, budget);
            std::size_t pos = 0;
            unsigned mask = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (pos < plan.promoted.size() && model[i].key() == plan.promoted[pos]) {
                    ++pos;
                    mask |= 1u << i;
                }
            }
            CHECK(pos == plan.promoted.size());
            bool found = false;
            auto best = feasible.front();
            unsigned priority = 0;
            for (const auto& set : feasible) {
                if (set.cost > budget) break;
                found |= set.mask == mask && set.cost == plan.bytes && set.gain == plan.kl_reduction;
                if (method == Strategy::exact) {
                    if (set.gain > best.gain) best = set;
                } else {
                    priority = std::max(priority, rank_key(set.mask, model, method));
                }
            }
            CHECK(found);
            if (method == Strategy::exact) {
                CHECK(plan.kl_reduction == best.gain);
                CHECK(plan.bytes == best.cost);
            } else {
                CHECK(rank_key(mask, model, method) == priority);
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 random(237);
    for (unsigned trial = 0; trial < 100; ++trial) {
        // Alternate dense byte costs and multi-GiB costs with tiny offsets.
        const std::uint64_t scale = trial % 2 ? 1ULL << 35 : 1;
        Model model{};
        for (std::uint32_t i = 0; i < n; ++i) {
            model[i] = {i % 3, i, static_cast<double>(random() % 5) / 8,
                        static_cast<double>(random() % 16),
                        (random() % 37 + 1) * scale + (scale > 1 ? i : 0)};
        }
        std::sort(model.begin(), model.end(), [](const auto& a, const auto& b) {
            return a.key() < b.key();
        });
        Limits limits{};
        for (std::uint32_t i = 0; i < limits.size(); ++i) {
            const auto cap = random() % (i == 0 ? 5 : 4);
            limits[i] = {i, random() % (cap + 1), cap};
        }
        verify(model, limits, scale);
    }
}
