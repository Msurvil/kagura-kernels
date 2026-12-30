#include "support.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tp = traj_packer;

int main() {
    checks::Recorder unused;
    for (const auto invalid : {0u, 1u, 2048u, 4097u, 65536u}) {
        checks::throws<std::invalid_argument>([&] { tp::Pipeline pipe({{invalid}, 1}, unused); });
        checks::throws<std::invalid_argument>([&] { tp::FfdPlanner planner(invalid, 1); });
    }
    checks::throws<std::invalid_argument>([&] { tp::Pipeline pipe({{}, 0}, unused); });
    checks::throws<std::length_error>([&] {
        tp::Pipeline pipe({{}, std::numeric_limits<std::size_t>::max()}, unused);
    });
    for (const auto policy : {tp::Policy{4096, 0}, tp::Policy{4096, 4097},
                              tp::Policy{4096, 1, 10001}, tp::Policy{4096, 1, 0, 10001}}) {
        checks::throws<std::invalid_argument>([&] { (void)tp::Scorer(policy); });
    }

    for (const auto context : {4096u, 8192u, 16384u, 32768u}) {
        checks::Recorder recorder;
        tp::Pipeline pipeline({{context}, 5, 111}, recorder);
        pipeline.push(checks::Record(15, 0).view());
        pipeline.push(checks::Record(16, 1).view());
        pipeline.push(checks::Record(context, 2).view());
        pipeline.push(checks::Record(context + 1, 3).view());
        pipeline.push(checks::Record(context - 16, 4).view());
        const auto audit = pipeline.finish();
        CHECK(audit.input_count == 5 && audit.accepted_count == 3 && audit.bin_count == 2);
        CHECK(audit.accepted_tokens == 2 * context && audit.utilization_pct() == 100.0);
        CHECK(recorder.bad.size() == 2);
        CHECK(recorder.bad[0].score.reasons == tp::Reason::too_short);
        CHECK(recorder.bad[1].score.reasons == tp::Reason::too_long);
        CHECK(!recorder.bad[1].score.repetition_bp);
        CHECK(recorder.bins[0].prefix == std::vector<std::uint32_t>{0, context});
        CHECK(recorder.bins[1].prefix == std::vector<std::uint32_t>{0, context - 16, context});
        for (const auto& bin : recorder.bins) {
            CHECK(bin.input.size() == context);
            CHECK(bin.view().can_attend(context - 1, context - 1));
            CHECK(!bin.view().can_attend(context, context - 1));
        }
        CHECK(recorder.bins[0].positions.back() == context - 1);
        CHECK(recorder.bins[1].positions.back() == 15);
        CHECK(!recorder.bins[1].view().can_attend(context - 16, context - 17));
    }

    checks::Recorder many;
    tp::Pipeline dense({{4096, 2}, 2048}, many);
    const checks::Record pair(2);
    for (int i = 0; i < 2048; ++i) dense.push(pair.view());
    CHECK(dense.finish().bin_count == 1);
    CHECK(many.bins.front().prefix.size() == 2049);
    CHECK(many.bins.front().docs.back() == 2047);
    CHECK(many.bins.front().positions.back() == 1);
    return 0;
}
