#include "check.hpp"
#include "rank_dp/allocator.hpp"

#include <limits>
#include <random>

using namespace rank_dp;

namespace {

std::uint64_t used(const Cost& cost, Unit unit) {
    return unit == Unit::parameters ? cost.parameters : cost.bytes;
}

// Independent enumeration of every complete assignment, with the same
// objective, budget and reverse input order for equally good solutions.
Allocation brute_force(std::span<const Module> modules, Budget budget) {
    Allocation best;
    best.error = std::numeric_limits<double>::infinity();
    Allocation trial;
    trial.ranks.resize(modules.size());
    std::size_t count = 1;
    for (std::size_t i = 0; i < modules.size(); ++i) {
        count *= ranks.size();
    }
    for (std::size_t code = 0; code < count; ++code) {
        auto digits = code;
        trial.cost = {};
        trial.error = 0;
        for (std::size_t i = 0; i < modules.size(); ++i) {
            const auto& m = modules[i];
            const auto k = digits % ranks.size();
            digits /= ranks.size();
            trial.ranks[i] = ranks[k];
            trial.error += m.errors[k];
            const auto p = (m.in_dim + m.out_dim) * ranks[k];
            trial.cost.parameters += p;
            trial.cost.bytes += p * m.bytes_per_parameter;
        }
        const auto spend = used(trial.cost, budget.unit);
        if (spend <= budget.limit &&
            (trial.error < best.error ||
             (trial.error == best.error && spend < used(best.cost, budget.unit)))) {
            best = trial;
        }
    }
    return best;
}

void verify(std::span<const Module> modules, Budget budget, const Allocation& out) {
    CHECK(out.ranks.size() == modules.size());
    Cost total;
    double residual = 0;
    for (std::size_t i = 0; i < modules.size(); ++i) {
        const auto it = std::find(ranks.begin(), ranks.end(), out.ranks[i]);
        CHECK(it != ranks.end());
        residual += modules[i].errors[it - ranks.begin()];
        const auto c = cost(modules[i], *it);
        total.parameters += c.parameters;
        total.bytes += c.bytes;
    }
    CHECK(total == out.cost);
    CHECK(used(total, budget.unit) <= budget.limit);
    CHECK(residual == out.error);
}

} // namespace

int main() {
    std::mt19937_64 random(731);
    for (std::size_t trial = 0; trial < 120; ++trial) {
        std::vector<Module> modules;
        for (std::size_t i = 0; i <= trial % 6; ++i) {
            Errors errors{};
            double slope = 0;
            errors.back() = static_cast<double>(random() % 7);
            for (std::size_t k = ranks.size() - 1; k > 0; --k) {
                slope += static_cast<double>(random() % 5);
                errors[k - 1] = errors[k] + slope * (ranks[k] - ranks[k - 1]);
            }
            if (trial % 4 < 2) {
                for (auto& error : errors) {
                    error /= 3.7 + static_cast<double>(i);
                }
            }
            modules.push_back({std::to_string(i), 1 + random() % 16, 1 + random() % 16,
                               errors, 1 + random() % 5});
        }
        Allocator solver(modules);
        for (const auto unit : {Unit::parameters, Unit::bytes}) {
            std::uint64_t maximum = 0;
            for (const auto& m : modules) {
                maximum += used(cost(m, 64), unit);
            }
            const Budget budget{unit, random() % (maximum + 1)};
            Allocation d, g, u;
            solver.exact(budget, d);
            solver.greedy(budget, g);
            solver.uniform(budget, u);
            verify(modules, budget, d);
            verify(modules, budget, g);
            verify(modules, budget, u);
            CHECK(d.error <= g.error && g.error <= u.error);
            CHECK(d == brute_force(modules, budget));
        }
    }
}
