#include "check.hpp"
#include "warm_seeder/seeder.hpp"

#include <array>
#include <bit>
#include <random>

namespace ws = warm_seeder;

namespace test {

// Enumerate every subset of the 15 (layer, expert) pairs, independently
// of row sorting and the marginal-gain heap.
void optimum(const ws::WarmSeeder& seeder, const ws::Histogram& histogram,
             ws::Ranking ranking) {
    const auto score = [&](std::size_t layer, std::size_t id) {
        return ranking == ws::Ranking::utility ? histogram.utility(layer)[id]
            : static_cast<double>(histogram.frequency(layer)[id]);
    };
    std::array<double, 16> best;
    best.fill(-1);
    for (unsigned mask = 0; mask < (1u << 15); ++mask) {
        double sum = 0;
        bool feasible = true;
        for (std::size_t layer = 0; layer < 3; ++layer) {
            const auto row = (mask >> (5 * layer)) & 31u;
            const auto& rule = seeder.limits()[layer];
            const auto count = static_cast<std::size_t>(std::popcount(row));
            if (count < rule.min_seeds || count > rule.max_seeds) {
                feasible = false;
                break;
            }
            for (auto id : rule.pinned) {
                if (row & (1u << id)) {
                    feasible = false;
                }
            }
            for (std::size_t id = 0; id < 5; ++id) {
                if (row & (1u << id)) {
                    sum += score(layer, id);
                }
            }
        }
        if (feasible) {
            auto& entry = best[static_cast<std::size_t>(std::popcount(mask))];
            entry = std::max(entry, sum);
        }
    }
    double target = -1;
    for (std::size_t budget = 0; budget < best.size(); ++budget) {
        target = std::max(target, best[budget]);
        if (target < 0) {
            CHECK(test::throws([&] { seeder.global(histogram, budget, ranking); }));
            continue;
        }
        const auto plan = seeder.global(histogram, budget, ranking);
        CHECK(plan == seeder.global(histogram, budget, ranking));
        CHECK(plan.size() == 3);
        std::size_t total = 0;
        double value = 0;
        std::array<std::size_t, 3> counts{};
        for (std::size_t layer = 0; layer < 3; ++layer) {
            const auto& rule = seeder.limits()[layer];
            counts[layer] = plan[layer].size();
            CHECK(counts[layer] >= rule.min_seeds && counts[layer] <= rule.max_seeds);
            std::array<bool, 5> used{};
            for (auto pinned : rule.pinned) {
                used[pinned] = true;
            }
            for (auto id : plan[layer]) {
                CHECK(id < 5 && !used[id]);
                used[id] = true;
                value += score(layer, id);
                ++total;
            }
        }
        CHECK(total <= budget && test::near(value, target));
        CHECK(seeder.fixed(histogram, counts, ranking) == plan);
    }
}

} // namespace test

int main() {
    const ws::WarmSeeder seeder(5, {{1, 2, {0}}, {0, 4, {2, 4}}, {2, 3, {}}});
    std::mt19937 random(4517);
    constexpr std::size_t tokens = 257;
    const std::array modes{ws::Weighting::uniform(), ws::Weighting::exponential(17.5),
                           ws::Weighting::linear_tail(40, 6),
                           ws::Weighting::dual_window(12, 0.5f, 30, 4)};
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
        ws::Histogram histogram(3, 5, tokens, modes[mode]);
        long double reference[3][5]{};
        std::uint64_t frequency[3][5]{};
        for (std::size_t pos = tokens; pos-- > 0;) {
            const auto age = tokens - pos - 1;
            long double weight = 1;
            if (mode == 1) {
                weight = std::pow(0.5L, static_cast<long double>(age) / 17.5L);
            } else if (mode == 2 && age < 40) {
                weight = 6 - static_cast<long double>(age) / 8;
            } else if (mode == 3) {
                weight = pos < 12 ? 0.5L : (age < 30 ? 4 : 0);
            }
            for (std::size_t layer = 0; layer < 3; ++layer) {
                const auto start = static_cast<ws::ExpertId>(random() % 5);
                const std::array<ws::ExpertId, 3> ids{start, (start + 1) % 5, (start + 3) % 5};
                std::array<float, 3> gates{};
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    gates[i] = static_cast<float>(random() % 4096) / 4096.0f;
                    reference[layer][ids[i]] += weight * gates[i];
                    ++frequency[layer][ids[i]];
                }
                CHECK(histogram.add(layer, {pos, ids, gates}));
            }
        }
        for (std::size_t layer = 0; layer < 3; ++layer) {
            for (std::size_t id = 0; id < 5; ++id) {
                CHECK(test::near(histogram.utility(layer)[id],
                                 static_cast<double>(reference[layer][id])));
                CHECK(histogram.frequency(layer)[id] == frequency[layer][id]);
            }
        }
        test::optimum(seeder, histogram, ws::Ranking::utility);
        test::optimum(seeder, histogram, ws::Ranking::frequency);
    }
}
