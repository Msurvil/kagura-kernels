#include "check.hpp"

using namespace waterfall;
using namespace test;

int main() {
    const Work mixed{2e9, 3e8, 8e7, 5e7, 300e9};
    const Roof compute = roofline(peaks, mixed);
    check(compute.resource == Resource::Compute);
    near(compute.ms, 6.0);
    check(roofline(peaks, {}).resource == Resource::None);
    check(roofline(peaks, {1e9, 1e8}).resource == Resource::HBM);

    Round round(peaks);
    const auto gpu = round.add({Lane::GpuCompute, 4.0, {2e9}});
    const auto cpu = round.add({Lane::CpuMoE, 4.0, {.ddr5_bytes = 3e8}});
    const auto read = round.add({Lane::StorageRead, 8.0, {.nvme_bytes = 5e7}});
    const auto copy = round.add({Lane::PcieH2D, 5.0, {.pcie_bytes = 8e7}}, {read});
    const auto end = round.add({Lane::SyncTail, 1.0}, {gpu, cpu, copy});
    const auto result = evaluate(round);
    check(result.stages[gpu].floor.resource == Resource::HBM);
    check(result.stages[cpu].floor.resource == Resource::DDR5);
    check(result.stages[read].floor.resource == Resource::NVMe);
    check(result.stages[copy].floor.resource == Resource::PCIe);
    near(result.stages[gpu].sol_percent, 50.0);
    near(result.stages[cpu].sol_percent, 75.0);
    near(result.stages[read].sol_percent, 62.5);
    near(result.stages[copy].sol_percent, 80.0);
    near(result.stages[end].sol_percent, 0.0);
    near(result.metrics.round_ms, 14.0);
    near(result.metrics.roof_ms, 9.0);
    near(result.metrics.sol_percent, 900.0 / 14.0);

    // A shared resource can dominate even when the ideal critical path is short.
    Round shared(peaks);
    shared.add({Lane::GpuCompute, 4.0, {3e9}});
    shared.add({Lane::PcieH2D, 3.0, {2e9}});
    const auto bound = evaluate(shared);
    near(bound.metrics.round_ms, 4.0);
    near(bound.metrics.roof_ms, 5.0);
    near(bound.metrics.sol_percent, 125.0);
    shared.stage(0).ms = 1.5;
    near(evaluate(shared).stages[0].sol_percent, 200.0);

    // The measured and ideal longest paths need not coincide.
    Round different(peaks);
    different.add({Lane::GpuCompute, 10.0, {.flops = 50e9}});
    different.add({Lane::CpuMoE, 6.0, {.ddr5_bytes = 5e8}});
    near(evaluate(different).metrics.sol_percent, 50.0);
}
