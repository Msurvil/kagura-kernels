#include "pin_mon/pin_budget_controller.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
using pin_mon::GiB;
using pin_mon::Tier;

void require(bool ok) {
    if (!ok) {
        std::cerr << "Benchmark invariant or OS sample failed\n";
        std::exit(EXIT_FAILURE);
    }
}

void measure_sampler() {
    const pin_mon::HostRamSampler sampler;
    const auto first = sampler.sample();
    require(first.has_value());
    std::cout << "Host RAM " << static_cast<double>(first->total_phys) / GiB << " GiB\n";
    for (int i = 0; i < 64; ++i) {
        require(sampler.sample().has_value());
    }
    std::array<double, 2000> times{};
    double sum = 0;
    for (auto& us : times) {
        const auto start = Clock::now();
        const auto sample = sampler.sample();
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        require(sample.has_value());
        sum += us;
    }
    std::sort(times.begin(), times.end());
    std::cout << "OS sample (" << times.size() << ", us) mean " << sum / times.size()
              << " p50 " << times[times.size() / 2 - 1]
              << " p95 " << times[times.size() * 95 / 100 - 1]
              << " p99 " << times[times.size() * 99 / 100 - 1] << '\n';
}

template<std::size_t Workers>
void measure_pins() {
    constexpr std::size_t pairs = 1000000;
    static_assert(pairs % Workers == 0);
    constexpr std::uint64_t bytes = 65536;
    std::array<double, 5> rates{};
    for (auto& rate : rates) {
        pin_mon::PinBudgetController controller;
        controller.update(pin_mon::HostRamSample{96 * GiB, 96 * GiB, 128 * GiB, 0, 0});
        std::barrier<> gate(Workers + 1);
        std::array<std::jthread, Workers> threads;
        for (auto& thread : threads) {
            thread = std::jthread([&] {
                gate.arrive_and_wait();
                gate.arrive_and_wait();
                for (std::size_t i = 0; i < pairs / Workers; ++i) {
                    require(controller.try_reserve_pin(bytes));
                    require(controller.release_pin(bytes));
                }
                gate.arrive_and_wait();
            });
        }
        gate.arrive_and_wait();
        const auto start = Clock::now();
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        rate = 2.0 * pairs / seconds;
        const auto state = controller.snapshot();
        require(state.current_pinned == 0 && state.peak_pinned <= Workers * bytes);
    }
    std::sort(rates.begin(), rates.end());
    std::cout << Workers << " worker(s), median of " << rates.size() << " x " << pairs
              << " pairs, " << rates[rates.size() / 2] << " ops/s (2 ops/pair)\n";
}

const char* tier_name(Tier tier) {
    switch (tier) {
    case Tier::PinnedLocked: return "PinnedLocked";
    case Tier::PageableTier25: return "PageableTier25";
    case Tier::ColdStorage: return "ColdStorage";
    }
    return "?";
}

constexpr pin_mon::HostRamSample frame(std::uint64_t available, std::uint64_t commit_free) {
    return {96 * GiB, available * GiB, 128 * GiB, (128 - commit_free) * GiB, 0};
}

void simulate_pressure() {
    constexpr std::array trace{
        frame(96, 100), frame(60, 72), frame(40, 65), frame(20, 60),
        frame(22, 52), frame(9, 40), frame(14, 35), frame(16, 30),
        frame(24, 40), frame(52, 60), frame(64, 10), frame(72, 70),
    };
    constexpr auto cache = 48 * GiB;
    pin_mon::MockRamSampler sampler(trace);
    pin_mon::PinBudgetController controller;
    std::cout << "\nSimulated 96 GiB host, 48 GiB cache (GiB)\n"
                 " avail commit_free            tier   cap   shed   pinned   pageable   cold\n";
    for (const auto& reading : trace) {
        const auto plan = controller.poll(sampler);
        require(plan.telemetry == reading);
        const auto shed = plan.bytes_to_downgrade();
        require(controller.release_pin(shed));
        const auto kept = plan.current_pinned - shed;
        if (plan.tier == Tier::PinnedLocked) {
            require(controller.try_reserve_pin(std::min(cache, plan.max_pin_bytes) - kept));
        } else {
            require(!controller.try_reserve_pin(GiB));
        }
        const auto state = controller.snapshot();
        const auto pinned = state.current_pinned;
        const auto cold = state.fallback_tier() == Tier::ColdStorage ? cache : 0;
        require(pinned <= cache - cold && pinned <= state.max_pin_bytes);
        require(state.bytes_to_downgrade() == 0);
        std::cout << std::setw(6) << reading.avail_phys / GiB
                  << std::setw(12) << (reading.commit_limit - reading.commit_used) / GiB
                  << std::setw(16) << tier_name(state.tier)
                  << std::setw(6) << state.max_pin_bytes / GiB << std::setw(7) << shed / GiB
                  << std::setw(9) << pinned / GiB << std::setw(11) << (cache - pinned - cold) / GiB
                  << std::setw(7) << cold / GiB << '\n';
    }
    const auto final = controller.snapshot();
    require(final.current_pinned == cache && final.peak_pinned == cache);
    require(final.downgraded_bytes == 88 * GiB && final.rejected_attempts == 6);
    require(controller.release_pin(cache));
    const auto drained = controller.snapshot();
    require(drained.current_pinned == 0);
    std::cout << "Peak " << drained.peak_pinned / GiB << " GiB, downgraded "
              << drained.downgraded_bytes / GiB << " GiB, rejected " << drained.rejected_attempts
              << ", outstanding " << drained.current_pinned << " bytes\n";
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(3);
    measure_sampler();
    measure_pins<1>();
    measure_pins<4>();
    simulate_pressure();
}
