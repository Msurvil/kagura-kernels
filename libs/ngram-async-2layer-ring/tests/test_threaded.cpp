#include "check.hpp"
#include <ngram/pipeline.hpp>

#include <algorithm>
#include <latch>
#include <stdexcept>

using namespace ngram;

namespace {

constexpr Layer start = 123;
constexpr Layer count = 2500;

class Operations final : public CpuOperations {
public:
    explicit Operations(bool overlap) : overlap_(overlap) {}

    void read(Layer layer, std::span<std::byte> host) noexcept override {
        CHECK(layer == next_read_++);
        if (overlap_ && layer == start + 2) {
            simultaneous_.arrive_and_wait();
        }
        std::fill(host.begin(), host.end(), static_cast<std::byte>(layer & 255));
    }

    void stage(Layer layer, std::span<const std::byte> host,
               std::span<std::byte> device) noexcept override {
        CHECK(layer == next_stage_++);
        if (overlap_ && layer == start + 1) {
            simultaneous_.arrive_and_wait();
        }
        std::copy(host.begin(), host.end(), device.begin());
    }

    void compute(Layer layer, std::span<const std::byte> device) noexcept override {
        CHECK(layer == next_compute_++);
        if (overlap_ && layer == start) {
            simultaneous_.arrive_and_wait();
        }
        for (auto b : device) {
            sum += std::to_integer<unsigned>(b);
        }
    }

    std::uint64_t sum{};

private:
    bool overlap_;
    std::latch simultaneous_{3};
    Layer next_read_{start}, next_stage_{start}, next_compute_{start};
};

} // namespace

int main() {
    constexpr std::size_t width = 257;
    std::uint64_t reference = 0;
    for (Layer i = start; i < start + count; ++i) {
        reference += (i & 255) * width;
    }
    CpuBackend cpu;
    TwoLayerPrefetchRing ring(cpu, 3, width);
    for (unsigned ahead = 0; ahead <= 2; ++ahead) {
        Operations ops(ahead == 2);
        const auto stats = run_threaded(ring, ops, start, count, ahead);
        CHECK(stats.occupied == 0 && stats.peak_occupied <= ahead + 1);
        CHECK(stats.consumptions == count && ops.sum == reference);
        CHECK(stats.stall_cycles <= stats.elapsed_cycles);
        CHECK(stats.buffer_utilization > 0 && stats.buffer_utilization <= 1);
        if (ahead == 2) {
            CHECK(stats.peak_occupied == 3);
        }
    }
    Operations ops(false);
    CHECK(run_threaded(ring, ops, start, 0).occupied == 0);
    CHECK(test::throws<std::invalid_argument>([&] { (void)run_threaded(ring, ops, start, 1, 3); }));
    auto pending = ring.try_read(start).value();
    CHECK(test::throws<std::logic_error>([&] { (void)run_threaded(ring, ops, start, 1); }));
    CHECK(pending.done.signal() && ring.discard(start));
    SimBackend sim;
    TwoLayerPrefetchRing simulated(sim, 3, width);
    CHECK(test::throws<std::invalid_argument>([&] { (void)run_threaded(simulated, ops, start, 1); }));
}
