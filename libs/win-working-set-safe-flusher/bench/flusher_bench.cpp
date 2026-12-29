#include "../support/mapping.hpp"
#include "wsf/simulator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace wsf;
using support::Mapping;
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1024 * 1024;
constexpr PolicyConfig config{100, 200, 300, 4, 3};
constexpr std::array<std::uint64_t, 16> pressure_trace{
    400, 400, 400, 400, 150, 120, 90, 120, 260, 310, 400, 400, 99, 95, 400, 400
};

template<class Measure>
double median(Measure measure) {
    (void)measure();
    std::array<double, 9> samples{};
    for (auto& sample : samples) {
        sample = measure();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void decision_benchmark() {
    constexpr std::uint64_t count = 1'000'000;
    std::uint64_t scans = 0;
    const double ns = median([&] {
        PressurePolicy policy(config);
        const auto start = Clock::now();
        for (std::uint64_t epoch = 0; epoch < count; ++epoch) {
            const auto free_bytes = pressure_trace[epoch % pressure_trace.size()];
            const auto decision = policy.decide(free_bytes, epoch);
            scans += decision.decision == Decision::Scan;
        }
        const auto time = Clock::now() - start;
        return std::chrono::duration<double, std::nano>(time).count() / count;
    });
    std::cout << "Policy decision  " << ns << " ns/decision  (" << scans
              << " scans including warmup)\n";
}

void region_benchmark(Mapping::Kind kind) {
    constexpr std::size_t bytes = 4 * mib;
    const bool file = kind == Mapping::Kind::File;
    Mapping mapping(kind, bytes);
    RegionRegistry registry(1);
    const auto tag = file ? RegionClass::ColdMappedFile : RegionClass::ScratchArena;
    const auto id = registry.add(mapping.data(), bytes, tag, 0).value();
    TargetedFlusher flusher(registry, config);
    std::uint64_t epoch = 0;
    const auto name = file ? "File flush       " : "Scratch discard  ";
    const double us = median([&] {
        std::fill_n(mapping.data(), bytes, static_cast<std::byte>((epoch + 1) % 256));
        if (!registry.touch(id, epoch)) {
            throw std::logic_error("failed to refresh region");
        }
        epoch += config.cold_epochs;
        const auto start = Clock::now();
        const auto report = flusher.poll(0, epoch);
        const auto time = Clock::now() - start;
        if (report.last_error.status == Status::Unsupported) {
            return -1.0;
        }
        if (report.failed || report.file_bytes_processed + report.scratch_bytes_discarded != bytes) {
            std::cerr << name << "system error " << report.last_error.system_error << '\n';
            throw std::runtime_error("native region operation failed");
        }
        return std::chrono::duration<double, std::micro>(time).count() / (bytes / mib);
    });
    if (us < 0) {
        std::cout << name << "unsupported on this system\n";
    } else {
        std::cout << name << us << " us/MiB\n";
    }
}

void simulation_benchmark() {
    std::vector<SimulationStep> trace;
    for (std::uint64_t epoch = 0; epoch < 4096; ++epoch) {
        const auto tier = std::rotl(std::uint64_t{0xffff}, static_cast<int>((epoch % 8) * 4));
        trace.push_back({epoch, pressure_trace[epoch % pressure_trace.size()], 0xff, tier,
                         epoch % 16 == 15 ? 0xfu : 0u, epoch % 32 == 15 ? 0xffu : 0u});
    }
    const auto result = simulate(trace, config);
    std::cout << "Simulated soft faults  global " << result.global.soft_faults
              << "  targeted " << result.targeted.soft_faults << "  prevented "
              << result.faults_prevented() << "  reduction " << result.fault_reduction_percent()
              << "%\nTier-2 resident hit rate  global " << 100 * result.global.tier2_hit_rate()
              << "%  targeted " << 100 * result.targeted.tier2_hit_rate() << "%\n";
}
} // namespace

int main() try {
    std::cout << std::fixed << std::setprecision(2)
              << "Median of 9 samples, " << wsf::page_size() << "-byte pages\n";
    decision_benchmark();
    region_benchmark(Mapping::Kind::File);
    region_benchmark(Mapping::Kind::Scratch);
    simulation_benchmark();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
