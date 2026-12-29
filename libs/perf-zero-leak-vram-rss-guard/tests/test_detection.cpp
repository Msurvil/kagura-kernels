#include "check.hpp"
#include "leak_guard/guard.hpp"

using namespace leak_guard;

namespace {

constexpr std::uint64_t chunk = 64 * 1024;

struct Injector final : Sampler {
    ResourceSample state{1024, 4096, 5, 0, 0};
    bool initialized{};

    void infer(Metric target) {
        if (!initialized) {
            state.rss_bytes += 8 * chunk;
            state.virtual_bytes += 32 * chunk;
            *state.vram_bytes += 16 * chunk;
            initialized = true;
        }
        switch (target) {
        case Metric::rss: state.rss_bytes += chunk; break;
        case Metric::virtual_memory: state.virtual_bytes += chunk; break;
        case Metric::fd: ++state.fd_count; break;
        case Metric::vram: *state.vram_bytes += chunk; break;
        case Metric::close_wait: ++*state.close_wait_count; break;
        case Metric::count: break; // Clean control.
        }
    }
    std::optional<ResourceSample> sample() override { return state; }
};

} // namespace

int main() {
    constexpr std::uint32_t trials = 100;
    std::size_t detected{};
    std::size_t false_positives{};
    for (std::uint32_t trial = 0; trial < trials; ++trial) {
        const std::uint32_t cycles = trial + 1;
        const LeakRegressionGuard guard({.warmup_iterations = 1 + trial % 7,
                                         .measured_iterations = cycles});
        Injector clean;
        const auto control = guard.run(clean, [&] { clean.infer(Metric::count); });
        CHECK(control.exit_code() != 2);
        false_positives += control.exit_code() == 1;

        for (std::size_t id = 0; id < metric_count; ++id) {
            Injector leaky;
            const auto target = static_cast<Metric>(id);
            const auto result = guard.run(leaky, [&] { leaky.infer(target); });
            detected += result.status == Status::leaked;
            const auto step = (target == Metric::fd || target == Metric::close_wait) ? 1 : chunk;
            for (std::size_t j = 0; j < metric_count; ++j) {
                const auto& m = result.metrics[j];
                CHECK(m.slope_exceeded() == (id == j));
                CHECK(m.delta_exceeded() == (id == j));
                CHECK(m.slope == (id == j ? static_cast<double>(step) : 0.0));
                CHECK(m.delta_magnitude() == (id == j ? step * cycles : 0));
            }
        }
    }
    CHECK(detected == trials * metric_count);
    CHECK(false_positives == 0);
}
