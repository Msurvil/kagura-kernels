#include "check.hpp"
#include <ngram/pipeline.hpp>

#include <algorithm>
#include <array>

using namespace ngram;

namespace {

constexpr std::size_t length = 113;
constexpr Layer first = 37;
struct Cost { Tick read, stage, compute; };
using Trace = std::array<Cost, length>;

struct Model final : Pipeline {
    SimBackend& clock;
    const Trace& costs;
    Trace starts{};

    Model(SimBackend& time, const Trace& workload) : clock(time), costs(workload) {}

    void read(ReadWork w) noexcept override {
        const auto i = static_cast<std::size_t>(w.layer - first);
        starts[i].read = clock.now();
        w.host[0] = static_cast<std::byte>(i);
        CHECK(w.done.signal(costs[i].read));
    }

    void stage(StageWork w) noexcept override {
        const auto i = static_cast<std::size_t>(w.layer - first);
        starts[i].stage = clock.now();
        w.device[0] = w.host[0];
        CHECK(w.done.signal(costs[i].stage));
    }

    void compute(ComputeWork w) noexcept override {
        const auto i = static_cast<std::size_t>(w.layer - first);
        starts[i].compute = clock.now();
        CHECK(w.device[0] == static_cast<std::byte>(i));
        CHECK(w.done.signal(costs[i].compute));
    }
};

void compare(const Trace& costs, unsigned ahead, std::size_t depth) {
    SimBackend clock;
    TwoLayerPrefetchRing ring(clock, depth, 1);
    Model model(clock, costs);
    const auto m = run_pipeline(ring, model, first, length, ahead);

    // Solve the serial-engine dependency times independently, layer by layer.
    Tick read_end = 0, stage_end = 0, compute_end = 0;
    Tick stalls = 0, hits = 0, occupancy = 0;
    std::array<Tick, length> releases{};
    for (std::size_t i = 0; i < length; ++i) {
        const auto window = i > ahead ? releases[i - ahead - 1] : 0;
        const auto read = std::max(read_end, window);
        read_end = read + costs[i].read;
        const auto stage = std::max(stage_end, read_end);
        stage_end = stage + costs[i].stage;
        const auto compute = std::max(compute_end, stage_end);
        stalls += compute - compute_end;
        hits += (compute == compute_end);
        compute_end = compute + costs[i].compute;
        releases[i] = compute_end;
        occupancy += compute_end - read;
        CHECK(model.starts[i].read == read);
        CHECK(model.starts[i].stage == stage);
        CHECK(model.starts[i].compute == compute);
    }
    CHECK(m.elapsed_cycles == compute_end && clock.now() == compute_end);
    CHECK(m.stall_cycles == stalls && m.prefetch_hits == hits);
    CHECK(m.consumptions == length && m.peak_occupied <= ahead + 1 && m.occupied == 0);
    const double expected = compute_end ? static_cast<double>(occupancy) /
                            static_cast<double>(compute_end * depth) : 0.0;
    CHECK(test::near(m.buffer_utilization, expected));
}

} // namespace

int main() {
    Trace trace{};
    std::uint32_t seed = 0xf01dU;
    auto next = [&] {
        seed = seed * 1664525U + 1013904223U;
        return (seed >> 24) % 31U;
    };
    for (unsigned run = 0; run < 80; ++run) {
        for (unsigned ahead = 0; ahead <= 2; ++ahead) {
            compare(trace, ahead, 3 + run % 7);
        }
        for (auto& c : trace) {
            c = {next(), next(), next()};
        }
    }
}
