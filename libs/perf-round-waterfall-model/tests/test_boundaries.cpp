#include "check.hpp"
#include "waterfall/projector.hpp"

#include <limits>

using namespace waterfall;
using namespace test;

int main() {
    Round r(peaks);
    throws([&] { evaluate(r); });
    throws<std::out_of_range>([&] { r.add({}, {0}); });
    check(r.size() == 0);
    r.add({Lane::GpuCompute, 0.0});
    throws([&] { evaluate(r); });
    throws([&] { r.add({}, {0, 0}); });
    r.add({Lane::SyncTail, 1.0}, {0});
    near(evaluate(r).metrics.round_ms, 1.0);
    r.stage(0).work.flops = 1.0;
    throws([&] { evaluate(r); });
    r.stage(0).work = {};
    throws([&] { r.add_edge(0, 1); });
    throws([&] { r.add_edge(0, 0); });
    throws([&] { r.remove_edge(1, 0); });
    throws<std::out_of_range>([&] { r.add_edge(64, 1); });
    throws<std::out_of_range>([&] { r.stage(2); });
    r.add_edge(1, 0);
    throws([&] { evaluate(r); });
    r.remove_edge(1, 0);
    auto invalid = r;
    invalid.stage(1).lane = static_cast<Lane>(255);
    throws([&] { evaluate(invalid); });

    WaterfallProjector p(r);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double value : {-1.0, nan, inf, -inf}) {
        invalid = r;
        invalid.stage(0).ms = value;
        throws([&] { evaluate(invalid); });
        invalid = r;
        invalid.stage(1).work.pcie_bytes = value;
        throws([&] { evaluate(invalid); });
        const Change bad_time[]{ScaleLane{Lane::SyncTail, value}};
        throws([&] { p.apply({"Invalid time", bad_time}); });
        const Change bad_work[]{ScaleStage{1, 0.5, value}};
        throws([&] { p.apply({"Invalid work", bad_work}); });
    }
    for (double value : {0.0, -1.0, nan, inf}) {
        invalid = r;
        invalid.tokens_per_round = value;
        throws([&] { evaluate(invalid); });
        invalid = r;
        invalid.hardware.ddr5_gb_s = value;
        throws([&] { evaluate(invalid); });
    }
    for (double value : {-1.0, 1.0, inf, nan}) {
        throws([&] { p.tornado(value); });
    }
    const Change missing[]{ScaleStage{max_stages, 1.0}};
    throws<std::out_of_range>([&] { p.apply({"Missing", missing}); });
    near(p.metrics().round_ms, 1.0);

    const double huge = std::numeric_limits<double>::max();
    invalid = r;
    invalid.stage(0).ms = huge;
    invalid.stage(1).ms = huge;
    throws<std::overflow_error>([&] { evaluate(invalid); });
    invalid = r;
    invalid.tokens_per_round = huge;
    throws<std::overflow_error>([&] { evaluate(invalid); });

    Round full(peaks);
    for (StageId i = 0; i < max_stages; ++i) {
        full.add({Lane::GpuCompute, 0.125});
        if (i > 0) {
            full.add_edge(i, i - 1);
        }
    }
    const auto longest = evaluate(full);
    near(longest.metrics.round_ms, 8.0);
    near(longest.stages[0].start_ms, 7.875);
    near(longest.stages[63].start_ms, 0.0);
    throws<std::length_error>([&] { full.add({}); });
    full.add_edge(0, 63);
    throws([&] { evaluate(full); });
}
