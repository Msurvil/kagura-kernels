#include "checks.hpp"

int main() {
    ps::Workspace workspace(64);
    ps::Hardware hw{200, 50, 100, 100, 4, 64, 2, 1};
    const std::array<ps::Expert, 4> active{{
        {1, 256, 1000}, {8, 1, 1000}, {5, 200, 1000}, {9, 64, 1000}
    }};
    const ps::Layer layer(active, hw);
    const auto tail = layer.threshold(64);
    CHECK(std::ranges::equal(tail.cpu_set(), std::array{8u, 9u}));
    CHECK(std::ranges::equal(tail.gpu_set(), std::array{1u, 5u}));
    CHECK(tail.timing.makespan_ticks == 40);
    ::test::same_plan(tail, layer.greedy());
    ::test::same_plan(tail, layer.optimal(workspace));
    ::test::same_plan(tail, layer.evaluate(std::array{9u, 8u}));
    CHECK(layer.threshold(0).gpu_count == 4);
    CHECK(layer.threshold(256).cpu_count == 4);
    CHECK(layer.threshold(63).cpu_count == 1);
    CHECK(ps::Layer(std::span{active}.first(1), hw).greedy().gpu_count == 1);
    hw.pcie_gbps = 5;
    CHECK(ps::Layer(std::span{active}.first(1), hw).greedy().cpu_count == 1);

    // Equal ratios create a prefix gap. The best split skips two experts.
    hw.pcie_gbps = 100;
    const std::array<ps::Expert, 4> uneven{{
        {4, 1, 200}, {3, 1, 300}, {2, 1, 400}, {1, 1, 500}
    }};
    const ps::Layer gap(uneven, hw);
    const auto greedy = gap.greedy();
    const auto optimal = gap.optimal(workspace);
    CHECK(greedy.timing.makespan_ticks == 18);
    CHECK(std::ranges::equal(greedy.cpu_set(), std::array{1u}));
    CHECK(optimal.timing.makespan_ticks == 14);
    CHECK(std::ranges::equal(optimal.cpu_set(), std::array{1u, 4u}));
    ::test::partition(gap, greedy);
    ::test::partition(gap, optimal);
}
