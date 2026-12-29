#include "check.hpp"

using namespace waterfall;
using namespace test;

int main() {
    Round round(peaks, 2.5);
    const auto launch = round.add({Lane::GraphLaunchOverhead, 0.5});
    const auto sync = round.add({Lane::SyncTail, 0.25});
    const auto gpu = round.add({Lane::GpuCompute, 3.0}, {launch});
    const auto read = round.add({Lane::StorageRead, 2.0}, {launch});
    const auto copy = round.add({Lane::PcieH2D, 1.5}, {read});
    const auto cpu = round.add({Lane::CpuMoE, 4.0}, {launch});
    const auto verify = round.add({Lane::GpuCompute, 1.0}, {gpu, copy, cpu});
    round.add_edge(verify, sync); // Reverse insertion order.
    const auto t = evaluate(round);
    check(t.count == 7);
    near(t.metrics.round_ms, 5.75);
    near(t.metrics.tok_s, 2500.0 / 5.75);
    check(t.metrics.bottleneck == Lane::CpuMoE);
    near(t.stages[verify].start_ms, 4.5);
    near(t.stages[sync].finish_ms, 5.75);
    near(t.stages[read].slack_ms, 0.5);
    near(t.stages[copy].slack_ms, 0.5);
    near(t.stages[gpu].slack_ms, 1.0);
    for (StageId i : {launch, cpu, verify, sync}) {
        check(t.stages[i].on_path && t.stages[i].slack_ms == 0.0);
    }

    round.stage(read).ms = 0.0;
    check(evaluate(round).metrics.round_ms == t.metrics.round_ms);
    round.stage(cpu).ms = 3.0;
    const auto tied = evaluate(round);
    check(tied.stages[gpu].on_path && !tied.stages[cpu].on_path);
    check(tied.stages[cpu].slack_ms == 0.0);
    check(tied.metrics.bottleneck == Lane::GpuCompute);
    near(tied.metrics.round_ms, 4.75);

    // A lane may contribute the most time across multiple critical stages.
    Round split(peaks);
    const auto first = split.add({Lane::GpuCompute, 2.0});
    const auto middle = split.add({Lane::CpuMoE, 3.0}, {first});
    split.add({Lane::GpuCompute, 2.0}, {middle});
    split.add({Lane::GpuCompute, 6.5});
    const auto serial = evaluate(split);
    near(serial.metrics.round_ms, 7.0);
    near(serial.stages[3].slack_ms, 0.5);
    check(serial.metrics.bottleneck == Lane::GpuCompute);

    const auto terminal = split.add({Lane::SyncTail, 0.0}, {2, 3});
    const auto with_barrier = evaluate(split);
    check(with_barrier.stages[terminal].on_path);
    near(with_barrier.metrics.round_ms, 7.0);
}
