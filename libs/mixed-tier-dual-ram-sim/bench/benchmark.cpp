#include <dualram/sweep.hpp>
#include <dualram/workload.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace dualram;
constexpr Model model{{64, 256, 8}, 8 * MiB, 4 * MiB, 50 * GiB, 12 * GiB};
constexpr HostSplit split{80, 40};
constexpr std::size_t warmup_rounds = 256;
constexpr std::size_t timed_rounds = 4096;
constexpr std::uint64_t seed = 20261229;

void measure(std::span<const Request> trace, std::string_view pattern, Policy policy) {
    const LayerConfig layout{16, 16, split, policy, policy, policy};
    Router router(model, layout);
    const auto stride = model.topology.requests_per_round();
    const auto prefix = warmup_rounds * stride;
    const auto measured = trace.subspan(prefix);
    std::vector<Tier> results(stride);
    const auto replay = Sweep(model, layout).simulate(std::array{split}, trace, prefix).front();
    std::array<double, 7> times{};
    for (auto& seconds : times) {
        router.reset();
        if (router.route_batch(trace.first(prefix)) != RouteStatus::Ok)
            throw std::runtime_error("warmup failed");
        router.clear_counters();
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < measured.size(); i += stride) {
            if (router.route_batch(measured.subspan(i, stride), results) != RouteStatus::Ok)
                throw std::runtime_error("routing failed");
        }
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (seconds <= 0 || !router.audit() || router.counters().total() != measured.size() ||
            router.counters() != replay.observed->counters || router.cold_bytes() != replay.observed->cold_bytes)
            throw std::runtime_error("timing or accounting failure");
    }
    std::sort(times.begin(), times.end());
    const auto ns = 1e9 * times[times.size() / 2] / static_cast<double>(measured.size());
    std::cout << pattern << ' ' << (policy == Policy::LRU ? "LRU" : "SLRU")
              << std::fixed << std::setprecision(3) << " Mlookups/s=" << 1000 / ns
              << " ns/lookup=" << ns << " modeled_ms/round=" << replay.round_ms
              << " mid_pct=" << 100 * replay.mid_coverage
              << " miss_pct=" << 100 * replay.rates[index(Tier::ColdMiss)]
              << " cold_bytes=" << replay.observed->cold_bytes << '\n';
}

void print_sweep(Format format) {
    const Sweep sweep(model, {16, 16});
    const auto trace = generate(model.topology, {Pattern::Drifting, warmup_rounds + 512, seed});
    const auto rows = sweep.simulate(sweep.splits(), trace,
                                     warmup_rounds * model.topology.requests_per_round());
    std::cout << format_table(rows, format, format == Format::Markdown);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--csv") print_sweep(Format::CSV);
    else if (argc == 2 && std::string_view(argv[1]) == "--markdown") print_sweep(Format::Markdown);
    else if (argc != 1) {
        std::cerr << "usage: dualram_bench [--csv|--markdown]\n";
        return 2;
    } else {
        std::cout << "seed=" << seed << " warmup_rounds=" << warmup_rounds
                  << " measured_rounds=" << timed_rounds << " samples=7 (median)\n";
        for (auto pattern : {Pattern::Zipf, Pattern::Drifting, Pattern::Bursty}) {
            const auto trace = generate(model.topology, {pattern, warmup_rounds + timed_rounds, seed});
            const auto label = pattern == Pattern::Zipf ? "zipf" :
                               pattern == Pattern::Drifting ? "drifting" : "bursty";
            for (auto policy : {Policy::LRU, Policy::SLRU}) measure(trace, label, policy);
        }
    }
}
