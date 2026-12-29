// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include <adl/affinity.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace std::chrono_literals;

struct options {
    unsigned samples = 1000;
    unsigned period_us = 1000;
    unsigned workers = 0;
    unsigned reserve = 4;
    unsigned simulate_e = 0;
};

options parse(int argc, char** argv) {
    options opts;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument("missing option value");
        const std::string_view name = argv[i];
        const std::string_view text = argv[i + 1];
        unsigned value{};
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end)
            throw std::invalid_argument("expected an unsigned integer");
        if (name == "--samples" && value && value <= 1000000) opts.samples = value;
        else if (name == "--period-us" && value && value <= 1000000) opts.period_us = value;
        else if (name == "--workers" && value && value <= adl::cpu_mask::limit) opts.workers = value;
        else if (name == "--reserve") opts.reserve = value;
        else if (name == "--simulate-e") opts.simulate_e = value;
        else throw std::invalid_argument("unknown option or value outside supported range");
    }
    return opts;
}

adl::topology simulate(const adl::topology& host, unsigned count) {
    auto cores = host.cores();
    if (count >= cores.size()) throw std::invalid_argument("simulation needs at least one P-core");
    std::vector<adl::core> data(cores.begin(), cores.end());
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i].capacity = i < data.size() - count ? 1u : 0u;
    return adl::topology(std::move(data));
}

constexpr auto make_weights() {
    load::weights w{};
    for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(i * 17 + 43));
    return w;
}

std::uint64_t burn(std::stop_token stop, load::dot_function dot, unsigned seed) {
    static constexpr auto w = make_weights();
    load::bytes x{};
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<std::uint8_t>(i + seed);
    std::uint64_t checksum = 0;
    while (!stop.stop_requested()) {
        for (unsigned i = 0; i < 256; ++i) {
            checksum += static_cast<std::uint32_t>(dot(x, w));
            x[i] = static_cast<std::uint8_t>(checksum);
        }
    }
    return checksum;
}

void measure(const char* name, const options& opts, const adl::cpu_mask& workers,
             unsigned probe, load::dot_function dot) {
    using clock = std::chrono::steady_clock;
    const std::chrono::microseconds period(opts.period_us);
    std::vector<double> late(opts.samples);
    std::vector<std::uint64_t> checksums(opts.workers);
    std::atomic<unsigned> ready{0};
    std::atomic<bool> failed{false};
    std::vector<std::jthread> pool;
    pool.reserve(opts.workers);

    // Start all workers before narrowing the probe thread's affinity. On
    // Linux a newly created thread inherits its creator's current mask.
    for (unsigned i = 0; i < opts.workers; ++i) {
        pool.emplace_back([&, i](std::stop_token stop) {
            adl::affinity_guard guard(workers);
            if (!guard.active()) failed = true;
            ++ready;
            if (guard.active()) {
                checksums[i] = burn(stop, dot, i);
                if (guard.restore()) failed = true;
            }
        });
    }
    while (ready.load() != opts.workers) std::this_thread::sleep_for(1ms);
    if (failed) throw std::runtime_error("worker affinity failed");

    adl::affinity_guard pin(adl::cpu_mask{probe});
    if (!pin.active()) throw std::system_error(pin.error(), "pin probe");
    std::this_thread::sleep_for(100ms);
    auto deadline = clock::now();
    std::uint64_t missed = 0;
    for (auto& sample : late) {
        deadline += period;
        std::this_thread::sleep_until(deadline);
        const auto delay = clock::now() - deadline;
        sample = std::chrono::duration<double, std::micro>(delay).count();
        // Skip deadlines already missed rather than recording catch-up
        // iterations that never put the probe to sleep.
        const auto skipped = delay / period;
        missed += static_cast<std::uint64_t>(skipped);
        deadline += period * skipped;
    }
    if (auto ec = pin.restore()) throw std::system_error(ec, "restore probe");
    for (auto& worker : pool) worker.request_stop();
    pool.clear();
    if (failed) throw std::runtime_error("worker restoration failed");

    std::uint64_t checksum = 0;
    for (auto value : checksums) checksum += value;
    std::sort(late.begin(), late.end());
    const auto percentile = [&](std::size_t p) {
        return late[(late.size() * p + 99) / 100 - 1];
    };
    std::cout << name << " worker_cpus=" << workers.count() << std::fixed << std::setprecision(2)
              << " p50_us=" << percentile(50) << " p95_us=" << percentile(95)
              << " p99_us=" << percentile(99) << " max_us=" << late.back()
              << " missed=" << missed << " checksum=" << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        auto opts = parse(argc, argv);
        const auto host = adl::detect_topology();
        const auto machine = opts.simulate_e ? simulate(host, opts.simulate_e) : host;
        if (!opts.workers) opts.workers = machine.available().count();
        const auto plan = machine.plan(opts.reserve);
        unsigned probe = machine.cores().back().cpus.front();
        for (const auto& core : machine.cores()) {
            if (plan.reserved.contains(core.cpus.front())) probe = core.cpus.front();
        }
        const auto kernel = load::supported_kernels().back();
        std::cout << "topology=" << (opts.simulate_e ? "simulated" : "detected")
                  << " cores=" << machine.cores().size() << " e_cores=" << machine.efficiency_cores()
                  << " reserved=" << plan.reserved_cores << " probe_cpu=" << probe
                  << " workers=" << opts.workers << " kernel=" << kernel.name
                  << " samples=" << opts.samples << " period_us=" << opts.period_us << '\n';
        measure("shared", opts, machine.available(), probe, kernel.dot);
        if (plan.reserved_cores)
            measure("reserved", opts, plan.workers, probe, kernel.dot);
        else
            std::cout << "No reservation. Use --simulate-e N to label N trailing cores as E.\n";
        if (adl::current_affinity() != host.available())
            throw std::runtime_error("probe affinity changed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\nUsage: adl_jitter [--samples N] [--period-us N] "
                     "[--workers N] [--reserve N] [--simulate-e N]\n";
        return 1;
    }
}
