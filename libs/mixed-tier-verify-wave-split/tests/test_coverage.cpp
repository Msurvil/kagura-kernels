#include "reference.hpp"

#include <random>

using namespace test;

int main() {
    std::mt19937 rng(23117u);
    Planner planner;
    const ExpertId hot[]{0, 2, 4, 6, 6, 8, 0x80000000u};
    std::array<ExpertId, 256> routes;
    for (std::size_t m = 1; m <= 8; ++m) {
        for (const auto k : {1u, 4u, 8u, 16u, 32u}) {
            auto input = std::span(routes).first(m * k);
            const Batch batch{input, m, k, hot};
            for (std::size_t limit = 1; limit <= 32; ++limit) {
                for (const auto pool : {3u, 27u, 101u, 65521u}) {
                    for (auto& id : input) {
                        id = static_cast<ExpertId>(rng() % pool);
                    }
                    for (const auto algorithm : algorithms) {
                        const auto plan = planner.split(batch, limit, algorithm);
                        verify(batch, limit, algorithm, plan);
                    }
                }
            }
        }
    }

    // Shared rows exercise every bit in a group, including token seven.
    for (std::size_t i = 0; i < routes.size(); ++i) {
        routes[i] = static_cast<ExpertId>(i % 32);
    }
    const Batch common{routes, 8, 32};
    for (const auto algorithm : algorithms) {
        const auto plan = planner.split(common, 23, algorithm);
        verify(common, 23, algorithm, plan);
        if (algorithm != Algorithm::token_order) {
            for (const auto& wave : plan.waves) {
                for (const auto& a : wave.assignments) {
                    CHECK(a.tokens == 0xff);
                }
            }
        }
    }
}
