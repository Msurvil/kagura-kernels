#include <ecore/governor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

template<class Value>
Value percentile(std::vector<Value>& samples, std::size_t percent) {
    const auto index = (samples.size() * percent + 99) / 100 - 1;
    const auto target = samples.begin() + static_cast<std::ptrdiff_t>(index);
    std::nth_element(samples.begin(), target, samples.end());
    return *target;
}

bool affinity_benchmark(const ecore::DesktopCoreGovernor& gov) {
    const auto last = gov.worker_count() - 1;
    std::vector<double> elapsed(5000);
    bool success = true;
    // Exiting this thread also discards its affinity.
    std::thread worker([&] {
        for (std::size_t i = 0; i < 100 + elapsed.size(); ++i) {
            const auto slot = i % 2 == 0 ? 0 : last;
            const auto start = Clock::now();
            if (!gov.pin_worker(slot)) {
                success = false;
                return;
            }
            const auto end = Clock::now();
            if (i >= 100) {
                elapsed[i - 100] = std::chrono::duration<double, std::nano>(end - start).count();
            }
        }
    });
    worker.join();
    if (!success) {
        std::cerr << "Affinity change rejected by the OS\n";
        return false;
    }
    const auto mean = std::accumulate(elapsed.begin(), elapsed.end(), 0.0) /
                      static_cast<double>(elapsed.size());
    std::cout << (last ? "Affinity switch" : "Same-CPU rebind") << " (CPU "
              << gov.worker_cpus().front() << " / " << gov.worker_cpus().back()
              << ", " << elapsed.size() << " calls)  mean " << mean
              << " ns  p50 " << percentile(elapsed, 50)
              << " ns  p99 " << percentile(elapsed, 99) << " ns\n";
    return true;
}

void probe_benchmark() {
    ecore::DesktopCoreGovernor gov(ecore::Topology::synthetic(8, 12));
    constexpr std::size_t samples = 4'000'000;
    std::size_t checksum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < samples; ++i) {
        gov.report_jitter(i % 4 == 0 ? 3ms : 0ms);
        checksum += gov.active_worker_count();
    }
    const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
    std::cout << "Probe and active-count read (one writer, no sleepers)  "
              << samples / seconds / 1e6 << " M samples/s  checksum " << checksum << '\n';
}

// One compositor task per trailing E-core. Each frame waits for all four
// tasks. Both experiments replay the same service times and residual quanta.
int compositor_p99(std::size_t reserve, bool adaptive) {
    ecore::DesktopCoreGovernor gov(ecore::Topology::synthetic(8, 12),
                                   {.reserved_tail_ecores = reserve});
    std::mt19937 generator(2026);
    std::vector<int> frames(50'000);
    for (auto& latency : frames) {
        std::array<bool, 20> occupied{};
        for (const auto cpu : gov.worker_cpus().first(gov.active_worker_count())) {
            occupied[cpu] = true;
        }
        int peak_wait = 0;
        for (std::size_t cpu = 16; cpu < 20; ++cpu) {
            const auto service = 400 + static_cast<int>(generator() % 600);
            const auto residual = static_cast<int>(generator() % 4000);
            const auto wait = occupied[cpu] ? residual : 0;
            peak_wait = std::max(peak_wait, wait);
            latency = std::max(latency, service + wait);
        }
        if (adaptive) {
            gov.report_jitter(std::chrono::microseconds(peak_wait));
        }
    }
    return percentile(frames, 99);
}

} // namespace

int main() {
    const auto machine = ecore::Topology::detect();
    const ecore::DesktopCoreGovernor gov(machine);
    std::cout << std::fixed << std::setprecision(2) << "Detected topology  ";
    if (machine.efficiency_cores().empty()) {
        std::cout << machine.performance_cores().size() << "C (homogeneous)";
    } else {
        std::cout << machine.performance_cores().size() << "P+"
                  << machine.efficiency_cores().size() << 'E';
    }
    std::cout << "  logical " << machine.logical_count() << "  workers " << gov.worker_count()
              << "  reserved logical " << gov.desktop_mask().count() << '\n';
    const auto pinned = affinity_benchmark(gov);
    probe_benchmark();
    const auto baseline = compositor_p99(0, false);
    const auto adaptive = compositor_p99(0, true);
    const auto reserved = compositor_p99(4, true);
    std::cout << "Simulated compositor p99 (8P+12E, 50000 frames)  unrestricted "
              << baseline << " us  adaptive only " << adaptive << " us  default "
              << reserved << " us  reduction " << 100.0 * (baseline - reserved) / baseline
              << "%\n";
    return pinned ? 0 : 1;
}
