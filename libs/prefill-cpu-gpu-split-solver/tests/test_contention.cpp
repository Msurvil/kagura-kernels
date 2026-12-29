#include "checks.hpp"

int main() {
    ps::Hardware hw{100, 80, 40, 1000, 8, 100, 2, 1};
    std::array<ps::Expert, 2> experts{{{1, 1, 80000}, {2, 2, 20000}}};
    const ps::Layer short_copy(experts, hw);
    const auto first = short_copy.threshold(1).timing;
    CHECK(first.stall_ticks == 100);
    CHECK(first.cpu_ticks == 1100);
    CHECK(first.gpu_ticks == 620);
    CHECK(first.makespan_ticks == 1100);
    CHECK(short_copy.threshold(0).timing.stall_ticks == 0);
    CHECK(short_copy.threshold(2).timing.stall_ticks == 0);

    // A longer GEMM does not extend the window of host traffic.
    hw.gpu_gbps = 10;
    CHECK(ps::Layer(experts, hw).threshold(1).timing.stall_ticks == 100);
    hw.gpu_gbps = 1000;
    experts[1].weight_bytes = 80000;
    const auto second = ps::Layer(experts, hw).threshold(1).timing;
    CHECK(second.stall_ticks == 200);
    CHECK(second.cpu_ticks == 1200);
    CHECK(second.gpu_ticks == 2280);

    experts[0].tokens = 200;
    const auto compute = ps::Layer(experts, hw).evaluate(std::array{ps::ExpertId{1}}).timing;
    CHECK(compute.cpu_ticks == 2000);
    CHECK(compute.gpu_ticks == 2080);
    CHECK(compute.stall_ticks == 0);

    experts[0].tokens = 1;
    hw.ddr_gbps = 120;
    CHECK(ps::Layer(experts, hw).threshold(1).timing.stall_ticks == 0);
    hw.ddr_gbps = 100;
    hw.cpu_gbps = 200;
    hw.pcie_gbps = 200;
    const auto capped = ps::Layer(experts, hw).threshold(1).timing;
    CHECK(capped.stall_ticks == 800);
    CHECK(capped.makespan_ticks == 1680);

    // Halving only the shared ceiling leaves both solo rates unchanged.
    // Concurrent service now costs more than executing both jobs on CPU.
    ps::Workspace workspace(4);
    hw = {2, 1, 1, 2, 1, 1, 2, 1};
    const ps::Layer independent(experts, hw);
    const auto split = independent.optimal(workspace);
    CHECK(split.cpu_count == 1 && split.timing.makespan_ticks == 120000);
    ::test::same_plan(independent.greedy(), split);
    hw.ddr_gbps = 1;
    const ps::Layer shared(experts, hw);
    CHECK(shared.threshold(1).timing.makespan_ticks == 200000);
    const auto host = shared.optimal(workspace);
    CHECK(host.cpu_count == 2 && host.timing.makespan_ticks == 160000);
    ::test::same_plan(shared.greedy(), host);
}
