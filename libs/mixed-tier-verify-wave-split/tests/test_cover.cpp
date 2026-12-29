#include "check.hpp"

#include <algorithm>
#include <bit>
#include <random>

using namespace test;

// Search expert subsets, independently of the planner's token-subset search.
static int completed(std::span<const unsigned> needs, unsigned selected) {
    int count = 0;
    for (const auto row : needs) {
        count += row != 0 && (row & ~selected) == 0;
    }
    return count;
}

int main() {
    Planner planner;
    std::mt19937 rng(15431u);
    std::array<ExpertId, 8 * 6> routes;
    for (std::size_t m = 1; m <= 8; ++m) {
        for (std::size_t k = 1; k <= 6; ++k) {
            for (int trial = 0; trial < 30; ++trial) {
                std::array<unsigned, 8> needs{};
                unsigned remaining = 0;
                for (std::size_t i = 0; i < m * k; ++i) {
                    routes[i] = static_cast<ExpertId>(rng() % 9);
                    needs[i / k] |= 1u << routes[i];
                    remaining |= needs[i / k];
                }
                const Batch batch{std::span(routes).first(m * k), m, k};
                const auto cap = 1 + trial % 5;
                const auto plan = planner.split(batch, cap, Algorithm::set_cover);
                CHECK(plan.status == Status::ok);
                for (const auto& wave : plan.waves) {
                    int best = 0;
                    for (unsigned s = remaining; s != 0; s = (s - 1) & remaining) {
                        if (std::popcount(s) <= cap) {
                            best = (std::max)(best, completed(needs, s));
                        }
                    }
                    unsigned chosen = 0;
                    for (const auto& a : wave.assignments) {
                        chosen |= 1u << a.expert;
                    }
                    CHECK((chosen & ~remaining) == 0);
                    CHECK(completed(needs, chosen) == best);
                    for (auto& row : needs) {
                        row &= ~chosen;
                    }
                    remaining &= ~chosen;
                }
                CHECK(remaining == 0);
            }
        }
    }
}
