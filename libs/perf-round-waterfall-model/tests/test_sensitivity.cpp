#include "check.hpp"
#include "waterfall/projector.hpp"

using namespace waterfall;
using namespace test;

int main() {
    Round round(peaks);
    const auto a = round.add({Lane::GpuCompute, 10.0, {9.5e9}});
    const auto b = round.add({Lane::CpuMoE, 9.0});
    round.add({Lane::SyncTail, 1.0}, {a, b});
    WaterfallProjector p(round);
    const auto ranks = p.tornado(0.2);
    check(ranks[0].lane == Lane::GpuCompute);
    near(ranks[0].saved_ms, 0.5); // Roof at 9.5 ms.
    near(ranks[0].cost_ms, 2.0);
    check(ranks[1].lane == Lane::CpuMoE);
    near(ranks[1].saved_ms, 0.0);
    near(ranks[1].cost_ms, 0.8); // Slower CPU overtakes GPU.
    check(ranks[2].lane == Lane::SyncTail);
    near(ranks[2].width_ms(), 0.4);
    check(ranks[3].lane == Lane::PcieH2D);
    check(ranks[4].lane == Lane::StorageRead);
    check(ranks[5].lane == Lane::GraphLaunchOverhead);
    for (std::size_t i = 3; i < ranks.size(); ++i) {
        near(ranks[i].width_ms(), 0.0);
    }
    near(p.metrics().round_ms, 11.0);

    round.stage(a).work = {};
    round.stage(b).ms = 10.0;
    const auto ties = WaterfallProjector(round).tornado();
    check(ties[0].lane == Lane::GpuCompute && ties[1].lane == Lane::CpuMoE);
    near(ties[0].saved_ms, 0.0);
    near(ties[1].saved_ms, 0.0);
    near(ties[0].cost_ms, 1.0);
    near(ties[1].cost_ms, 1.0);

    const auto zero = p.tornado(0.0);
    for (std::size_t i = 0; i < zero.size(); ++i) {
        check(zero[i].lane == static_cast<Lane>(i));
        near(zero[i].width_ms(), 0.0);
    }
}
