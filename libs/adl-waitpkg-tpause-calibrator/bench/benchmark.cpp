#include <adl/waitpkg.hpp>

#include "jitter.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using namespace adl::waitpkg;
using namespace std::chrono;

struct options {
    std::size_t samples = 2000;
    bool tune = false;
};

constexpr auto usage = "Usage: waitpkg-bench [--samples 1..1000000] [--tune]\n";

bool parse(int argc, char** argv, options& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--tune") {
            opts.tune = true;
        } else if (flag == "--samples" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, opts.samples);
            if (result.ec != std::errc{} || result.ptr != end ||
                opts.samples == 0 || opts.samples > 1'000'000) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

std::string_view label(strategy method) {
    switch (method) {
    case strategy::c0_2: return "TPAUSE C0.2";
    case strategy::c0_1: return "TPAUSE C0.1";
    case strategy::pause: return "PAUSE";
    case strategy::spin: return "spin";
    case strategy::yield: return "yield";
    }
    return "unknown";
}

void measure(const wait_plan& plan, std::span<std::uint64_t> errors) {
    for (int i = 0; i < 64; ++i) {
        plan.wait();
    }

    std::size_t early = 0;
    for (auto& error : errors) {
        const auto start = steady_clock::now();
        plan.wait();
        const auto elapsed = duration_cast<nanoseconds>(steady_clock::now() - start);
        const auto delta = elapsed - plan.target();
        early += delta < 0ns;
        error = static_cast<std::uint64_t>(abs(delta).count());
    }
    const auto [p50, p95, p99] = bench::summarize(errors);
    std::cout << std::setw(9) << plan.target().count() << std::setw(14) << label(plan.method())
              << std::setw(11) << plan.ticks() << std::setw(9) << early
              << std::setw(10) << p50 << std::setw(10) << p95 << std::setw(10) << p99 << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view{argv[1]} == "--help") {
        std::cout << usage;
        return 0;
    }
    options opts;
    if (!parse(argc, argv, opts)) {
        std::cerr << usage;
        return 2;
    }
    const calibrator cal;
    const auto cpu = cal.features();
    const bool hardware = cal.prepare(min_target)->method() == strategy::c0_2;
    std::cout << "TSC=" << cpu.tsc << " invariant=" << cpu.invariant_tsc
              << " WAITPKG=" << cpu.waitpkg << " ticks/ns=" << std::fixed
              << std::setprecision(6) << cal.ticks_per_ns() << '\n';
    if (!hardware) {
        std::cout << "C0.2 and C0.1 both use the PAUSE fallback (reported once).\n";
    }
    std::cout << (opts.tune ? "Tuned" : "Full interval") << ", " << opts.samples
              << " samples per row. Absolute error in ns.\n"
              << "target_ns        method      ticks    early       P50       P95       P99\n";

    std::vector<std::uint64_t> errors(opts.samples);
    constexpr std::array<nanoseconds, 7> targets{500ns, 1us, 2us, 5us, 10us, 20us, 50us};
    for (const auto target : targets) {
        for (auto method : {strategy::c0_2, strategy::c0_1, strategy::pause,
                            strategy::spin, strategy::yield}) {
            if (!hardware && (method == strategy::c0_1 || method == strategy::pause)) {
                continue;
            }
            const auto plan = opts.tune ? cal.tune(target, method) : cal.prepare(target, method);
            measure(*plan, errors);
        }
    }
}
