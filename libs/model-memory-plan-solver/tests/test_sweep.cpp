#include "support.hpp"
#include "mem_plan/report.hpp"

int main() {
    using namespace mem_plan;
    Problem p;
    p.hardware = {24 * GiB, 32 * GiB, 128 * GiB, GiB, 4 * GiB, 3 * GiB};
    p.model.layers.assign(4, {GiB, 8192, 8, 2 * GiB, 2});
    p.request.min_dyn_slots = 2;
    p.request.kl_penalty_us = 2e6;
    constexpr std::array contexts{4096u, 8192u, 16384u, 32768u, 65536u, 131072u};
    constexpr std::array concurrencies{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    constexpr std::array cards{16 * GiB, 24 * GiB, 32 * GiB, 48 * GiB, 80 * GiB, 96 * GiB};
    const auto plans = mem_plan::sweep(p, contexts, concurrencies, cards);
    CHECK(plans.size() == contexts.size() * concurrencies.size() * cards.size());
    std::size_t i = 0;
    for (auto tokens : contexts) for (auto c : concurrencies) {
        double previous = std::numeric_limits<double>::infinity();
        for (auto size : cards) {
            const auto& plan = plans[i++];
            CHECK(plan.request.concurrency == c && plan.request.context_tokens == tokens);
            CHECK(plan.hardware.vram_total == size);
            if (plan.feasible()) {
                auto instance = p;
                instance.hardware.vram_total = size;
                instance.request = plan.request;
                test::verify(instance, plan);
                CHECK(plan.objective_us <= previous + 1e-6);
                previous = plan.objective_us;
            } else {
                CHECK(!std::isfinite(previous));
            }
        }
    }
    CHECK(!plans[plans.size() - cards.size()].feasible());
    CHECK(plans[1].feasible() && plans[1].weighted_kl > 0);
    CHECK(plans[4].weighted_kl == 0 && plans[5].weighted_kl == 0);
    for (auto card : {4u, 5u}) {
        CHECK(plans[card].vram_used > 64 * GiB && plans[card].core_bytes == 48 * GiB);
        for (const auto& layer : plans[card].layers) CHECK(layer.vram_hit == 1);
    }
    CHECK(p.hardware.vram_total == 24 * GiB);
    Solver engine;
    auto tight = mem_plan::to_json(engine.solve(p));
    p.hardware.vram_total = 96 * GiB;
    CHECK(mem_plan::to_json(engine.solve(p)) == mem_plan::to_json(plans[5]));
    p.hardware.vram_total = 24 * GiB;
    CHECK(tight == mem_plan::to_json(engine.solve(p)));
    CHECK(mem_plan::sweep(p, contexts, {}, cards).empty());
}
