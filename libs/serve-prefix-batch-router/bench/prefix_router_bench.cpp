#include "simulation.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

namespace {
namespace pr = prefix_router;
constexpr std::uint32_t batch_size = 8;
constexpr std::uint32_t rate = 256;
constexpr std::uint32_t waves = 32;
constexpr std::uint32_t burst = 96;

void append(std::vector<pr::Token>& prompt, std::uint32_t count, pr::Token start) {
    for (std::uint32_t i = 0; i < count; ++i) prompt.push_back(start + i);
}

std::vector<simulation::Sample> workload() {
    std::mt19937 rng(20261229);
    const auto draw = [&](std::uint32_t n) { return static_cast<std::uint32_t>(rng() % n); };
    std::vector<simulation::Sample> trace;
    trace.reserve(waves * burst);
    for (std::uint32_t wave = 0; wave < waves; ++wave) {
        for (std::uint32_t i = 0; i < burst; ++i) {
            const auto serial = wave * burst + i;
            const auto tier = static_cast<std::uint8_t>(draw(4));
            simulation::Sample job{wave * 256 + draw(12), 4 + draw(21), tier, {}};
            if (i >= 84) {
                // Isolated requests have no token in common with any other root.
                append(job.tokens, 128 + draw(129), 4000000 + serial * 256);
            } else {
                // 64 four-turn agent sessions and 20 independent lookups per burst.
                // Tenant and document stay fixed throughout a session.
                const bool agent = i < 64;
                const auto session = agent ? wave / 4 * 64 + i : 512 + serial;
                const auto tenant = agent ? (session * 11 + session / 16) % 16 : draw(16);
                const auto document = agent ? (session / 3 + session / 7) % 3 : draw(3);
                append(job.tokens, 96 + (tenant % 3) * 32, 1 + tenant * 256);
                append(job.tokens, 96 + document * 32, 10000 + document * 256);
                const auto history = agent ? (wave % 4) * 48 : 0;
                append(job.tokens, history + 24, 100000 + session * 256);
            }
            trace.push_back(std::move(job));
        }
    }
    std::stable_sort(trace.begin(), trace.end(), [](const auto& a, const auto& b) {
        return a.arrival < b.arrival;
    });
    return trace;
}

// Keep every slot busy with hits while 32 unrelated jobs wait. Each prompt
// ends in a unique token, so every batch takes exactly two simulated ms.
std::vector<simulation::Sample> sustained() {
    std::vector<simulation::Sample> trace;
    for (pr::Token i = 0; i < 2048; ++i) {
        if (i == batch_size) {
            for (pr::Token j = 0; j < 32; ++j) {
                trace.push_back({2, 4, 0, std::vector<pr::Token>(32, 10 + j)});
            }
        }
        std::vector<pr::Token> prompt(32, 1);
        prompt.back() = 100 + i;
        trace.push_back({2 * (i / batch_size), 4, 1, std::move(prompt)});
    }
    return trace;
}

void measure(std::span<const simulation::Sample> trace, pr::Config cfg,
             pr::Policy policy, std::string_view name) {
    cfg.policy = policy;
    pr::PrefixBatchRouter router(cfg);
    const auto start = std::chrono::steady_clock::now();
    const auto report = simulation::run(trace, router, batch_size, rate);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    const auto& s = report.stats;
    if (policy == pr::Policy::PrefixAwareFair && s.late_dispatches) {
        throw std::logic_error("fair wait bound violated");
    }
    std::cout << std::left << std::setw(18) << name << std::right
              << std::fixed << std::setprecision(2)
              << std::setw(9) << report.saved_percent << std::setw(9) << report.hit_percent
              << std::setw(8) << report.p50_ms << std::setw(8) << report.p99_ms
              << std::setw(9) << s.max_observed_wait_ms << std::setw(10) << s.deadline_overrides
              << std::setw(7) << s.late_dispatches << std::setw(11) << s.evicted_tokens << std::setw(11) << s.reused_tokens
              << std::setw(11) << s.prompt_tokens << std::setprecision(0)
              << std::setw(12) << static_cast<double>(s.completed) / elapsed.count() << '\n';
}

void compare(std::string_view name, const std::vector<simulation::Sample>& trace, pr::Config cfg) {
    std::cout << name << ", " << trace.size() << " requests, KV " << cfg.kv_capacity_tokens
              << " tokens, batch " << batch_size << ", wait bound " << cfg.max_wait_ms << " ms\n"
              << "Policy              Saved %    Hit %     p50     p99  MaxWait  Override"
                 "   Late    Evicted     Reused     Tokens  Host req/s\n";
    measure(trace, cfg, pr::Policy::FCFS, "FCFS");
    measure(trace, cfg, pr::Policy::LPM, "LPM");
    measure(trace, cfg, pr::Policy::PrefixAwareFair, "PrefixAwareFair");
}
} // namespace

int main() {
    compare("Tenant bursts", workload(), {pr::Policy::FCFS, 112, 512, 2048, 270, 17, batch_size});
    compare("Sustained hits", sustained(), {pr::Policy::FCFS, 64, 32, 256, 20, 2, batch_size});
    return 0;
}
