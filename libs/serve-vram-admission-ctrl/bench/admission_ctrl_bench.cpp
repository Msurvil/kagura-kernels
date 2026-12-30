#include "storm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>

namespace bench {

using Clock = std::chrono::steady_clock;
constexpr std::size_t trials = 7;
constexpr std::size_t width = 64;
constexpr std::size_t rounds = 10000;
using Samples = std::array<double, trials>;

double median(Samples values) {
    std::sort(values.begin(), values.end());
    return values[trials / 2];
}

void latency() {
    using namespace admission;
    Config c;
    c.max_concurrency = width;
    c.burst_tokens = (std::numeric_limits<std::uint32_t>::max)();
    Controller ctrl(c);
    constexpr Request request{Priority::Interactive, 16, 16};
    std::array<Ticket, width> tickets{};
    Samples admit{}, release{}, pairs{};
    constexpr double operations = static_cast<double>(rounds * width);
    // Trial zero warms caches. Amortize timer reads over 64 calls for each phase.
    for (std::size_t trial = 0; trial <= trials; ++trial) {
        Clock::duration admissions{};
        Clock::duration releases{};
        for (std::size_t round = 0; round < rounds; ++round) {
            const auto start = Clock::now();
            for (auto& t : tickets) {
                const auto d = ctrl.try_admit(request, 0);
                storm::require(d.outcome == Outcome::Admitted);
                t = d.ticket;
            }
            const auto split = Clock::now();
            for (auto t : tickets) {
                storm::require(ctrl.release(t, 0));
            }
            const auto finish = Clock::now();
            admissions += split - start;
            releases += finish - split;
        }
        const auto start = Clock::now();
        for (std::size_t i = 0; i < rounds * width; ++i) {
            const auto d = ctrl.try_admit(request);
            storm::require(ctrl.release(d.ticket));
        }
        const auto elapsed = Clock::now() - start;
        if (trial) {
            using Ns = std::chrono::duration<double, std::nano>;
            admit[trial - 1] = Ns(admissions).count() / operations;
            release[trial - 1] = Ns(releases).count() / operations;
            pairs[trial - 1] = Ns(elapsed).count() / operations;
        }
    }
    const auto pair_time = bench::median(pairs);
    std::cout << std::fixed << std::setprecision(2)
              << "Single thread, median of " << trials << " runs, " << rounds * width
              << " calls per phase\n"
              << "Explicit time    admit " << bench::median(admit) << " ns/op   release "
              << bench::median(release) << " ns/op\n"
              << "Steady clock     " << pair_time << " ns/pair   "
              << 1000.0 / pair_time << " million pairs/s\n";
}

} // namespace bench

int main() {
    bench::latency();
    const auto m = storm::simulate();
    std::cout << "Simulated storm  2000 -> 6000 -> 2000 requests/s\n"
              << "Arrivals " << m.arrivals << "   completed " << m.completed
              << "   rejected " << m.rejected << "   outside spike " << m.outside_spike_rejects
              << "   max Retry-After " << m.max_retry << " ms\n"
              << "Peak KV " << m.peak_pages << "/" << storm::page_limit << " pages   peak queue "
              << m.peak_queue << "/" << storm::queue_limit << "   pause/resume pairs "
              << m.pauses << "\n"
              << "p99 wait " << m.p99_wait << " ms   p99 latency " << m.p99_latency
              << " ms   max latency " << m.max_latency << " ms   recovery "
              << m.recovery << " ms\n";
    return 0;
}
