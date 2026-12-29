#include "rdtscp_prof/profiler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
namespace prof = rdtscp_prof;
using Profiler = prof::CycleProfiler<1>;
using Timer = std::chrono::steady_clock;
constexpr std::size_t events = 1'000'000;
constexpr double budget_ns = 25.0;
volatile std::uint64_t observed;

template<class Work>
double measure(Profiler& profiler, std::size_t expected, Work work) {
    std::array<double, 7> samples{};
    for (auto& ns : samples) {
        profiler.reset();
        const auto begin = Timer::now();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        work();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const auto end = Timer::now();
        ns = std::chrono::duration<double, std::nano>(end - begin).count() / events;
        const auto* hist = profiler.histogram(0);
        if (hist->count() != expected) {
            std::abort();
        }
        if (expected != 0) {
            observed = hist->percentile(99);
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void print(const char* name, double ns) {
    std::printf("%-32s %8.3f ns/event  %8.2f M events/s\n", name, ns, 1000.0 / ns);
}
} // namespace

int main() {
    const auto& clock = prof::clock_info();
    auto& profiler = Profiler::local();
    const auto id = profiler.add_bucket("probe");
    std::printf("clock=%s  ticks/ns=%.8f  verification error=%.6f%%  histogram=%zu bytes\n",
                clock.uses_rdtscp ? "RDTSCP" : "steady_clock", clock.tsc_ghz,
                clock.verification_error * 100, sizeof(prof::HdrHistogram));
    std::printf("Median of 7 passes of %zu events each, wall time, no subtraction\n", events);

    const double raw = ::measure(profiler, 0, [&] {
        std::uint64_t checksum = 0;
        for (std::size_t i = 0; i < events; ++i) {
            checksum ^= clock.read();
        }
        observed = checksum;
    });
    const double pair = ::measure(profiler, 0, [&] {
        std::uint64_t checksum = 0;
        for (std::size_t i = 0; i < events; ++i) {
            const auto start = clock.read();
            checksum += clock.read() - start;
        }
        observed = checksum;
    });
    const double record = ::measure(profiler, events, [&] {
        for (std::size_t i = 0; i < events; ++i) {
            profiler.record_ticks(id, i % 1024);
        }
    });
    const double contiguous = ::measure(profiler, events, [&] {
        auto sequence = profiler.sequence();
        for (std::size_t i = 0; i < events; ++i) {
            const auto scope = sequence.scope(id);
        }
    });
    const double guard = ::measure(profiler, events, [&] {
        for (std::size_t i = 0; i < events; ++i) {
            const auto scope = profiler.scope(id);
        }
    });

    ::print("Serialized clock read", raw);
    ::print("Two serialized clock reads", pair);
    ::print("Histogram record", record);
    ::print("Contiguous scope (read + record)", contiguous);
    ::print("Independent RAII scope", guard);
    std::printf("Under %.0f ns: contiguous scope=%s  independent scope=%s\n", budget_ns,
                contiguous < budget_ns ? "yes" : "no", guard < budget_ns ? "yes" : "no");
}
