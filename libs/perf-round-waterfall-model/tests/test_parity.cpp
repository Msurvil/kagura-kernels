#include "check.hpp"
#include "waterfall/projector.hpp"

#include <random>

using namespace waterfall;
using namespace test;

namespace {

// Independent oracle for tiny graphs. Visit every path, including every prefix.
struct Paths {
    double longest{};
    double ideal{};
    std::array<double, 10> through{};

    void visit(const Round& round, StageId id, double elapsed, double floor,
               std::uint64_t visited) {
        const auto& stage = round.stage(id);
        elapsed += stage.ms;
        floor += std::max(stage.work.hbm_bytes / 1e9, stage.work.flops / 50e9);
        visited |= std::uint64_t{1} << id;
        longest = std::max(longest, elapsed);
        ideal = std::max(ideal, floor);
        for (StageId other = 0; other < round.size(); ++other) {
            if ((visited >> other) & 1U) {
                through[other] = std::max(through[other], elapsed);
            }
            if ((round.predecessors(other) >> id) & 1U) {
                visit(round, other, elapsed, floor, visited);
            }
        }
    }
};

} // namespace

int main() {
    std::mt19937 engine(0x2a1bU);
    for (int trial = 0; trial < 1000; ++trial) {
        Round round(peaks, 1.25);
        const std::size_t count = 1 + engine() % 10;
        std::array<StageId, 10> order{};
        double memory_ms = 0.0;
        double compute_ms = 0.0;
        for (StageId i = 0; i < count; ++i) {
            const double ms = static_cast<double>(1 + engine() % 128) / 32.0;
            const double memory = ms * static_cast<double>(engine() % 5) / 8.0;
            const double compute = ms * static_cast<double>(engine() % 5) / 8.0;
            const Work work{.hbm_bytes = memory * 1e9, .flops = compute * 50e9};
            round.add({static_cast<Lane>(engine() % lane_count), ms, work});
            memory_ms += memory;
            compute_ms += compute;
            order[i] = i;
            std::swap(order[i], order[engine() % (i + 1)]);
        }
        for (StageId i = 0; i < count; ++i) {
            for (StageId j = 0; j < i; ++j) {
                if (engine() % 3 == 0) {
                    round.add_edge(order[j], order[i]);
                }
            }
        }
        Paths paths;
        for (StageId i = 0; i < count; ++i) {
            paths.visit(round, i, 0, 0, 0);
        }
        const auto result = evaluate(round);
        check(result.metrics.round_ms == paths.longest);
        near(result.metrics.tok_s, 1250.0 / paths.longest);
        near(result.metrics.roof_ms, std::max({memory_ms, compute_ms, paths.ideal}));
        double path_ms = 0.0;
        for (StageId i = 0; i < count; ++i) {
            const auto& timing = result.stages[i];
            check(timing.slack_ms == paths.longest - paths.through[i]);
            check(timing.finish_ms - timing.start_ms == round.stage(i).ms);
            if (timing.on_path) {
                path_ms += round.stage(i).ms;
            }
        }
        check(path_ms == paths.longest);

        WaterfallProjector p(round);
        const auto target = engine() % count;
        const Change reduce[]{ScaleStage{target, 0.5}};
        const auto projected = p.apply({"Scale", reduce});
        check(projected.saved_ms >= 0.0 && projected.gained_tok_s >= 0.0);
        if (paths.through[target] < paths.longest) {
            check(projected.saved_ms == 0.0);
        }
    }
}
