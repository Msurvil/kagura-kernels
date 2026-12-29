#include <wddm_vram/guard.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {

using namespace wddm_vram;

constexpr Reservations live{14336, 4096, 2048, 1024, 512};
constexpr Config policy{.min_moe_mib = 1536, .min_kv_mib = 3072};
constexpr std::size_t samples = 9;
constexpr std::size_t checks = 1u << 20;
constexpr double threshold_ns = 150.0;

struct Input {
    Budget budget;
    Reservations request;
};

enum class Scenario { ready, three_actions, blocked, mixed };

auto inputs(Scenario scenario) {
    std::mt19937 random(24576);
    std::array<Input, 2048> trace{};
    for (auto& input : trace) {
        const MiB noise = random() % 512;
        input.request.scratch_mib = 1 + random() % 512;
        switch (scenario) {
        case Scenario::ready:
            input.budget = Budget::from_mib(24576, noise);
            break;
        case Scenario::three_actions:
            input.budget = Budget::from_mib(23040, 1024 + noise);
            break;
        case Scenario::blocked:
            input.budget = Budget::from_mib(23040, 2048 + noise);
            break;
        case Scenario::mixed:
            input.budget = Budget::from_mib(24576, random() % 4096);
            break;
        }
        input.budget.tracked_usage_bytes = live.total_mib() * bytes_per_mib;
        input.budget.current_usage_bytes += input.budget.tracked_usage_bytes;
    }
    return trace;
}

bool measure(const Guard& guard, Scenario scenario, const char* name) {
    using Clock = std::chrono::steady_clock;
    const auto trace = inputs(scenario);
    const auto run = [&](std::size_t count) {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& input = trace[i % trace.size()];
            const auto result = guard.check(input.budget, input.request);
            sum += result.watermark_mib + static_cast<unsigned>(result.status);
            for (const auto& action : result.actions()) {
                sum += action.before_mib - action.after_mib;
            }
        }
        return sum;
    };

    std::uint64_t checksum = run(checks / 8);
    std::array<double, samples> timings{};
    for (auto& ns : timings) {
        const auto start = Clock::now();
        checksum += run(checks);
        const auto elapsed = Clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / checks;
    }
    std::sort(timings.begin(), timings.end());
    const auto median = timings[samples / 2];
    std::printf("%-16s %8.2f ns/check   checksum %llu\n", name, median,
                static_cast<unsigned long long>(checksum));
    return median < threshold_ns;
}

} // namespace

int main() {
    const auto guard = wddm_vram::Guard::create(policy, live);
    if (!guard) {
        return EXIT_FAILURE;
    }
    std::printf("Median of %zu batches of %zu checks per scenario\n", samples, checks);
    bool pass = measure(*guard, Scenario::ready, "ready");
    pass &= measure(*guard, Scenario::three_actions, "three actions");
    pass &= measure(*guard, Scenario::blocked, "blocked");
    pass &= measure(*guard, Scenario::mixed, "mixed");
    if (!pass) {
        std::fprintf(stderr, "A median exceeded or equaled %.0f ns/check\n", threshold_ns);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
