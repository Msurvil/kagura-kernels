#include "leak_guard/report.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {

using namespace leak_guard;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t sample_count = 20000;
constexpr std::uint32_t run_count = 2000;
constexpr GuardConfig config{4, 128, true, true};
constexpr std::uint64_t chunk = 64 * 1024;

struct Scenario {
    std::string_view name;
    Metric leak;
};

constexpr Scenario scenarios[]{{"clean", Metric::count}, {"rss", Metric::rss},
                               {"fd", Metric::fd}, {"vram", Metric::vram},
                               {"virtual", Metric::virtual_memory},
                               {"close-wait", Metric::close_wait}};

class Inference final : public Sampler {
public:
    explicit Inference(Metric target) : target_(target) {}

    void cycle() noexcept {
        if (!initialized_) {
            usage_ = {8 * chunk, 32 * chunk, 6, 16 * chunk, 0};
            initialized_ = true;
        }
        switch (target_) {
        case Metric::rss: usage_.rss_bytes += chunk; break;
        case Metric::virtual_memory: usage_.virtual_bytes += chunk; break;
        case Metric::fd: ++usage_.fd_count; break;
        case Metric::vram: *usage_.vram_bytes += chunk; break;
        case Metric::close_wait: ++*usage_.close_wait_count; break;
        case Metric::count: break;
        }
    }

    std::optional<ResourceSample> sample() override { return usage_; }

private:
    Metric target_;
    bool initialized_{};
    ResourceSample usage_{};
};

Report run(Scenario scenario) {
    Inference model(scenario.leak);
    return LeakRegressionGuard(config).run(model, [&] { model.cycle(); });
}

int audit(std::string_view name, std::string_view format) {
    for (auto scenario : scenarios) {
        if (name == scenario.name && (format == "json" || format == "markdown")) {
            const auto result = run(scenario);
            std::cout << (format == "json" ? to_json(result) : to_markdown(result)) << '\n';
            return result.exit_code();
        }
    }
    std::cerr << "Expected a scenario (clean, rss, fd, vram, virtual, close-wait) "
                 "and format (json, markdown)\n";
    return 2;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int benchmark() {
    ResourceSampler native;
    for (int i = 0; i < 200; ++i) {
        if (!native.sample()) {
            std::cerr << "Native sampler warm-up failed\n";
            return 2;
        }
    }
    std::uint64_t descriptors{};
    const auto start = Clock::now();
    for (std::uint32_t i = 0; i < sample_count; ++i) {
        const auto reading = native.sample();
        if (!reading) {
            std::cerr << "Native sample failed\n";
            return 2;
        }
        descriptors += reading->fd_count;
    }
    const double elapsed = seconds_since(start);
    std::cout << std::fixed << std::setprecision(3)
              << "Native sampler, " << sample_count << " samples, "
              << static_cast<double>(descriptors) / sample_count << " mean FDs/handles, "
              << elapsed * 1e6 / sample_count << " us/sample, "
              << sample_count / elapsed << " samples/s\n"
              << "Simulated inference, " << run_count << " runs per scenario, "
              << config.warmup_iterations << " warm-ups and "
              << config.measured_iterations << " measured cycles per run\n";
    for (auto scenario : scenarios) {
        const auto begin = Clock::now();
        std::uint32_t flagged{};
        for (std::uint32_t i = 0; i < run_count; ++i) {
            const auto result = run(scenario);
            if (result.exit_code() == 2) {
                std::cerr << "Incomplete run in " << scenario.name << '\n';
                return 2;
            }
            flagged += result.status == Status::leaked;
        }
        const double seconds = seconds_since(begin);
        std::cout << scenario.name << "  " << seconds * 1e6 / run_count
                  << " us/run, " << config.measured_iterations * run_count / seconds
                  << " measured cycles/s, " << flagged << '/' << run_count << " flagged\n";
        const auto expected = scenario.leak == Metric::count ? 0u : run_count;
        if (flagged != expected) {
            return 1;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        return benchmark();
    }
    if (argc == 4 && std::string_view{argv[1]} == "--audit") {
        return audit(argv[2], argv[3]);
    }
    std::cerr << "Usage: leak_guard_bench [--audit SCENARIO json|markdown]\n";
    return 2;
}
