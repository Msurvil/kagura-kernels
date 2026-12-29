#include "test.hpp"
#include <dualram/workload.hpp>
#include <iterator>

using namespace dualram;

int main() {
    SplitMix64 rng(0);
    CHECK(rng.next() == 0xe220a8397b1dcdafULL);
    CHECK(rng.next() == 0x6e789e6aa1b965f4ULL);
    CHECK(rng.next() == 0x06c45d188009454fULL);
    const auto known = generate({2, 5, 3}, {Pattern::Zipf, 3, 0, 1.0});
    const std::uint32_t ids[]{1, 0, 3, 1, 0, 2, 4, 0, 2, 0, 1, 2, 4, 0, 1, 1, 0, 2};
    CHECK(known.size() == std::size(ids));
    for (std::size_t i = 0; i < known.size(); ++i) {
        CHECK(known[i].layer == i / 3 % 2);
        CHECK(known[i].expert_id == ids[i]);
    }

    const Topology topology{4, 31, 4};
    const auto stride = topology.requests_per_round();
    Workload workload{Pattern::Zipf, 500, 1234, 1.2, 7, 13, 3, 8};
    const auto stationary = generate(topology, workload);
    for (auto pattern : {Pattern::Zipf, Pattern::Drifting, Pattern::Bursty}) {
        workload.pattern = pattern;
        const auto trace = generate(topology, workload);
        CHECK(trace == generate(topology, workload));
        auto changed = workload;
        ++changed.seed;
        CHECK(trace != generate(topology, changed));
        CHECK(trace.size() == stride * workload.rounds);
        std::size_t prefill_matches = 0, decode_matches = 0;
        std::array<int, 31> counts{};
        for (std::size_t i = 0; i < trace.size(); ++i) {
            const auto round = i / stride;
            CHECK(trace[i].layer == i % stride / topology.top_k);
            CHECK(trace[i].expert_id < topology.num_experts);
            ++counts[trace[i].expert_id];
            for (std::size_t j = i - i % topology.top_k; j < i; ++j)
                CHECK(trace[i].expert_id != trace[j].expert_id);
            if (pattern == Pattern::Drifting) {
                const auto shift = round / workload.shift_every * workload.shift_by;
                CHECK(trace[i].expert_id == (stationary[i].expert_id + shift) % topology.num_experts);
            }
            if (i >= stride && trace[i] == trace[i - stride]) {
                const auto phase = round % (workload.prefill_rounds + workload.decode_rounds);
                if (phase < workload.prefill_rounds) ++prefill_matches;
                if (phase > workload.prefill_rounds) ++decode_matches;
            }
        }
        if (pattern == Pattern::Zipf) CHECK(counts[0] > 10 * counts.back());
        if (pattern == Pattern::Bursty) {
            CHECK(prefill_matches < trace.size() / 20);
            CHECK(decode_matches > trace.size() * 4 / 10);
        }
    }
    // Even a severely skewed distribution must return every ID exactly once.
    const auto full = generate({1, 33, 33}, {Pattern::Zipf, 1, 99, 1000});
    std::array<bool, 33> seen{};
    for (auto r : full) {
        CHECK(!seen.at(r.expert_id));
        seen[r.expert_id] = true;
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](bool b) { return b; }));
    CHECK(generate({1, std::numeric_limits<std::uint32_t>::max(), 1}, {Pattern::Bursty, 0}).empty());
    CHECK(generate({1, 1, 1}, {Pattern::Zipf, 1}) == std::vector<Request>{{0, 0}});
    expect_throw<std::invalid_argument>([&] { (void)generate({1, 1, 2}); });
    expect_throw<std::invalid_argument>([&] { (void)generate(topology, {Pattern::Drifting, 1, 0, 1, 0}); });
    workload.prefill_rounds = 0;
    expect_throw<std::invalid_argument>([&] { (void)generate(topology, workload); });
    expect_throw<std::invalid_argument>([] { (void)zipf_weights(3, -1); });
    expect_throw<std::invalid_argument>([] {
        (void)zipf_weights(3, std::numeric_limits<double>::quiet_NaN());
    });
    if constexpr (sizeof(std::size_t) == 8) {
        expect_throw<std::overflow_error>([&] {
            (void)generate(topology, {Pattern::Zipf, std::numeric_limits<std::size_t>::max()});
        });
    }
}
