#include "check.hpp"
#include "spec_sim/optimizer.hpp"

#include <algorithm>
#include <random>

namespace test {

void local_maximum() {
    const spec_sim::VerifyLatency verify[]{{100}, {100, 70}, {145}, {999}};
    const spec_sim::DraftLatency draft[]{{50}, {1}};
    const spec_sim::Model model({{100, 0, 0, 10, 10}, verify, draft}, {1, 1, 1});
    const spec_sim::Tree grid[]{{1}, {1, 1}, {1, 1, 1}, {4}, {}};
    const auto result = spec_sim::optimize(model, grid);
    CHECK(result.coordinate_rounds == 1);
    CHECK(result.coordinate_best.tree == spec_sim::Tree{1});
    CHECK(result.coordinate_best.allocation.draft_slots == 0);
    CHECK(result.best.tree == spec_sim::Tree{1, 1});
    CHECK(result.best.allocation.draft_slots == 1);
    CHECK(result.best.tokens_per_second > result.coordinate_best.tokens_per_second);
    CHECK(result.pruned_trees == 1);
    CHECK(spec_sim::best_at_slots(model, grid, 1)->tree == result.best.tree);
    CHECK(!spec_sim::best_at_slots(model, grid, 2));
    CHECK(spec_sim::optimize(model, {}).best.tree.depth() == 0);
}

void ties() {
    const spec_sim::VerifyLatency verify[]{{100}, {100}, {100}};
    const spec_sim::DraftLatency draft[]{{0}, {0}};
    const spec_sim::Hardware hw{{100, 0, 0, 10, 10}, verify, draft};
    const spec_sim::Model model(hw, {1, 0});
    spec_sim::Tree grid[]{{2}, {1, 1}};
    const auto first = spec_sim::optimize(model, grid).best;
    CHECK(first.tree == spec_sim::Tree{1, 1});
    CHECK(first.allocation.draft_slots == 0);
    std::ranges::reverse(grid);
    CHECK(spec_sim::optimize(model, grid).best.tree == first.tree);
    CHECK(spec_sim::optimize(spec_sim::Model(hw, {}), grid).best.tree.depth() == 0);
}

void exhaustive_reference() {
    std::mt19937 gen(16);
    const auto grid = spec_sim::enumerate_trees({5, 3, 8, 18});
    bool moved = false;
    for (int trial = 0; trial < 80; ++trial) {
        spec_sim::VerifyLatency verify[16];
        spec_sim::DraftLatency draft[10];
        spec_sim::Acceptance alpha;
        for (auto& v : verify) {
            v = {100.0 + gen() % 300, static_cast<double>(gen() % 15)};
        }
        for (auto& d : draft) {
            d = {1.0 + gen() % 65, static_cast<double>(gen() % 25)};
        }
        for (auto& a : alpha) {
            a = static_cast<double>(gen() % 101) / 100.0;
        }
        const auto axis = trial % 2 == 0 ? spec_sim::VerifyAxis::positions : spec_sim::VerifyAxis::width;
        const spec_sim::Model model({{512, 20, 15, 20, 43, 8}, verify, draft, axis}, alpha);
        double record = model.baseline().tokens_per_second;
        for (std::size_t s = 0; s < std::size(draft); ++s) {
            for (const auto& tree : grid) {
                if (const auto plan = model.evaluate(tree, s)) {
                    record = std::max(record, plan->tokens_per_second);
                }
            }
        }
        const auto result = spec_sim::optimize(model, grid);
        CHECK(result.best.tokens_per_second == record);
        CHECK(result.best.tokens_per_second >= result.coordinate_best.tokens_per_second);
        CHECK(result.best.allocation.used_bytes <= 512);
        moved |= result.coordinate_rounds > 1;
    }
    CHECK(moved);
}

} // namespace test

int main() {
    test::local_maximum();
    test::ties();
    test::exhaustive_reference();
}
