#include "check.hpp"
#include "waterfall/projector.hpp"

using namespace waterfall;
using namespace test;

int main() {
    Round measured(peaks, 4.0);
    const auto cpu = measured.add({Lane::CpuMoE, 6.0, {.ddr5_bytes = 4e8}});
    const auto read = measured.add({Lane::StorageRead, 3.0}, {cpu});
    const auto copy = measured.add({Lane::PcieH2D, 2.0, {.pcie_bytes = 2e7}}, {read});
    const auto verify = measured.add({Lane::GpuCompute, 1.0}, {cpu, copy});

    const Change overlap[]{RemoveEdge{cpu, read}};
    const Change hidden[]{ScaleLane{Lane::PcieH2D, 0.25}};
    const Change kernel[]{ScaleStage{cpu, 0.25}};
    const Change mixed[]{ScaleStage{cpu, 0.5, 0.5}, ScaleStage{read, 0.5}};
    const Wave waves[]{{"Overlap", overlap}, {"H2D", hidden}, {"CPU", kernel}, {"Mixed", mixed}};
    WaterfallProjector p(measured);
    std::array<Row, 5> rows;
    std::array<Tornado, 5> rankings;
    p.project(waves, rows, rankings, 0.2);
    check(rankings[0][0].lane == Lane::CpuMoE);
    near(rankings[0][0].width_ms(), 2.4);
    check(rankings.back()[0].lane == Lane::StorageRead);
    near(rankings.back()[0].width_ms(), p.tornado(0.2)[0].width_ms());
    constexpr double times[]{12.0, 7.0, 7.0, 5.0, 3.5};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Row& row = rows[i];
        near(row.metrics.round_ms, times[i]);
        near(row.metrics.tok_s, 4000.0 / times[i]);
        const auto& before = rows[i ? i - 1 : 0].metrics;
        near(row.saved_ms, before.round_ms - times[i]);
        near(row.gained_tok_s, row.metrics.tok_s - before.tok_s);
        near(row.delta_sol_points, row.metrics.sol_percent - before.sol_percent);
        check(row.saved_ms >= 0.0 && row.gained_tok_s >= 0.0);
    }
    check(rows[2].saved_ms == 0.0 && rows[2].gained_tok_s == 0.0);
    near(p.round().stage(copy).ms, 1.0);
    near(p.round().stage(cpu).ms, 2.0);
    near(p.round().stage(cpu).work.ddr5_bytes, 2e8);
    near(evaluate(measured).metrics.round_ms, 12.0);

    // Peak replacement and stage scaling in one wave use the final floor.
    Hardware upgrade = peaks;
    upgrade.pcie_gb_s *= 2.0;
    const Change hardware[]{ScaleLane{Lane::PcieH2D, 0.2}, SetHardware{upgrade}};
    near(p.apply({"New link", hardware}).saved_ms, 0.5);
    near(p.round().stage(copy).ms, 0.5);

    const Change slower[]{ScaleStage{read, 2.0}};
    throws([&] { p.apply({"Regression", slower}); });
    const Change cyclic[]{ScaleStage{verify, 0.5}, AddEdge{verify, read}};
    throws([&] { p.apply({"Cycle", cyclic}); });
    near(p.round().stage(read).ms, 1.5);
    near(p.round().stage(verify).ms, 1.0);
    near(p.metrics().round_ms, 3.0);
    near(evaluate(p.round()).metrics.round_ms, 3.0);
    throws<std::length_error>([&] { p.project(waves, std::span(rows).first(4)); });
    throws<std::length_error>([&] { p.project(waves, rows, std::span(rankings).first(4)); });
    near(p.metrics().round_ms, 3.0);

    // Faster HBM shifts the GPU floor from bandwidth to arithmetic.
    Round gpu(peaks);
    gpu.add({Lane::GpuCompute, 8.0, {.hbm_bytes = 4e9, .flops = 150e9}});
    gpu.add({Lane::SyncTail, 0.25}, {0});
    WaterfallProjector device(gpu);
    Hardware wider = peaks;
    wider.hbm_gb_s *= 2.0;
    const Change faster_memory[]{SetHardware{wider}};
    near(device.apply({"HBM", faster_memory}).saved_ms, 2.0);
    near(device.round().stage(0).ms, 6.0);
    near(device.round().stage(1).ms, 0.25);
    near(evaluate(device.round()).stages[0].sol_percent, 50.0);
    check(evaluate(device.round()).stages[0].floor.resource == Resource::Compute);
}
