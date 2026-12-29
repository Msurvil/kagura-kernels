#include "check.hpp"
#include "draft_overlap/report.hpp"

#include <cmath>

int main() {
    draft_overlap::Costs symmetric;
    symmetric.doorbell_us = symmetric.gpu_launch_us = 0.0;
    symmetric.h2d_per_miss_us = symmetric.h2d_setup_us = 0.0;
    symmetric.gpu_per_hit_us = symmetric.vnni_per_miss_us = 1.0;
    symmetric.cpu_threads = 1;
    const draft_overlap::LayerModel pair(2, symmetric);
    // G = hits and C = misses, so E[tail] = 2(1-h)^2 and E[G] = 2h.
    for (double eps : {0.0, 0.0001, 0.01, 0.25, 1.0}) {
        const auto f = pair.frontier(eps);
        test::require(f.min_gpu_hits == 1);
        test::near(f.strict_hit_rate, 1.0);
        test::near(f.balance_hit_rate, 0.5);
        test::near(f.tolerance_hit_rate, (2.0 + eps - std::sqrt(eps * eps + 4.0 * eps)) / 2.0);
    }
    test::near(pair.binomial(0.5).exposed_cpu_us, 0.5);

    // For K=1 the balance point is C/(G+C), even across very different scales.
    symmetric.vnni_per_miss_us = 1e-40;
    const draft_overlap::LayerModel tiny_cost(1, symmetric);
    test::near(tiny_cost.frontier().balance_hit_rate, 1e-40, 1e-54);
    test::near(tiny_cost.frontier().tolerance_hit_rate, 1e-38, 1e-52);

    draft_overlap::visit_models(draft_overlap::Sweep::full, {},
        [](const draft_overlap::LayerModel& model, const draft_overlap::Costs&) {
            const auto f = model.frontier();
            const auto max_misses = model.active() - f.min_gpu_hits;
            test::near(model.layer(max_misses).exposed_cpu_us(), 0.0);
            test::require(model.layer(max_misses + 1).exposed_cpu_us() > 0.0);
            const auto balance = model.binomial(f.balance_hit_rate);
            test::near(balance.gpu_us, balance.cpu_us);
            test::require(!balance.fully_hidden);
            const auto practical = model.binomial(f.tolerance_hit_rate);
            test::require(practical.exposed_cpu_us <= 0.01 * practical.gpu_us);
            const auto below = model.binomial(f.tolerance_hit_rate - 1e-9);
            test::require(below.exposed_cpu_us > 0.01 * below.gpu_us);
            test::near(f.strict_hit_rate, 1.0);
            test::near(model.frontier(0.0).tolerance_hit_rate, f.strict_hit_rate);
        });

    draft_overlap::Costs c;
    c.gpu_launch_us = 1000.0;
    const draft_overlap::LayerModel rare(64, c);
    const auto close = rare.binomial(0.9);
    test::near(close.overlap_us, close.gpu_us, 0.0);
    test::near(close.exposure_probability, 1e-64, 1e-76);
    test::require(close.exposed_cpu_us > 0.0 && !close.fully_hidden);
    const auto underflow = rare.binomial(std::nextafter(1.0, 0.0));
    test::require(underflow.exposed_cpu_us == 0.0 && !underflow.fully_hidden);
    test::near(rare.frontier().strict_hit_rate, 1.0);

    const double original = draft_overlap::LayerModel(8).frontier().tolerance_hit_rate;
    c = {};
    c.cpu_threads = 16;
    test::require(draft_overlap::LayerModel(8, c).frontier().tolerance_hit_rate < original);
    c = {};
    c.wddm_sync_us = 4.0;
    test::require(draft_overlap::LayerModel(8, c).frontier().tolerance_hit_rate < original);
}
