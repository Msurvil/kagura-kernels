#include "checks.hpp"

int main() {
    ps::Workspace workspace(512);
    std::array<ps::Expert, 6> experts{{
        {0, 1, 1600}, {3, 1, 1600}, {6, 1, 1600}, {9, 1, 1600}, {12, 1, 1600}, {15, 1, 1600}
    }};
    const ps::Hardware hw{200, 50, 100, 100, 4, 64, 2, 1};
    const ps::Layer baseline(experts, hw);
    const auto tied = baseline.optimal(workspace);
    CHECK(std::ranges::equal(tied.cpu_set(), std::array{0u, 3u, 6u}));
    ::test::same_plan(baseline.greedy(), tied);
    const auto by_id = [](const ps::Expert& a, const ps::Expert& b) { return a.id < b.id; };
    do {
        const ps::Layer layer(experts, hw);
        ::test::same_plan(tied, layer.greedy());
        ::test::same_plan(tied, layer.optimal(workspace));
    } while (std::next_permutation(experts.begin(), experts.end(), by_id));

    experts[0].tokens = 256;
    experts[2].weight_bytes = 700;
    experts[4].tokens = 48;
    ps::Hardware mixed_hw;
    mixed_hw.quantum_ns = 1;
    const ps::Layer mixed(experts, mixed_hw);
    const auto greedy = mixed.greedy();
    const auto exact = mixed.optimal(workspace);
    const auto threshold = mixed.threshold(1);
    do {
        const ps::Layer layer(experts, mixed_hw);
        ::test::same_plan(greedy, layer.greedy());
        ::test::same_plan(exact, layer.optimal(workspace));
        ::test::same_plan(threshold, layer.threshold(1));
    } while (std::next_permutation(experts.begin(), experts.end(), by_id));
}
