#include "check.hpp"
#include "spec_sim/simulate.hpp"

#include <algorithm>

int main() {
    const spec_sim::VerifyLatency verify[]{{210}, {215, 8}, {360, 11}, {520, 17}};
    const spec_sim::DraftLatency draft[]{{80, 11}, {61, 8}, {32, 5}};
    const spec_sim::Hardware hw{{500, 30, 20, 10, 15}, verify, draft, spec_sim::VerifyAxis::width};
    const spec_sim::Acceptance curves[]{
        {0.35, 0.17, 0.26, 0.40, 0.11, 0.20, 0.24, 0.09},
        {0.81, 0.67, 0.87, 0.40, 0.72, 0.68, 0.50, 0.60},
        {0.99, 0.98, 0.94, 0.97, 0.87, 0.91, 0.83, 0.75}
    };
    const spec_sim::Tree shapes[]{{1, 1, 1, 1, 1, 1, 1, 1}, {2, 1, 2, 1}, {1, 3, 1}};
    double worst = 0.0;
    unsigned cases = 0;
    for (const auto& curve : curves) {
        const spec_sim::Model model(hw, curve);
        for (const auto& tree : shapes) {
            for (std::size_t s = 0; s < std::size(draft); ++s) {
                const auto plan = model.evaluate(tree, s);
                CHECK(plan);
                const auto mc = spec_sim::simulate(model, tree, s, 100'000, 2026 + s);
                CHECK(mc.tokens == 100'000);
                const double error = std::abs(mc.tokens_per_second / plan->tokens_per_second - 1.0);
                CHECK(error < 0.01);
                worst = std::max(worst, error);
                ++cases;
            }
        }
    }
    std::printf("%u simulations of 100000 tokens, worst relative error %.4f%%\n", cases, 100 * worst);
}
