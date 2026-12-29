#include "workload.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace {

template<std::size_t N>
bool measure() {
    using namespace grad_ckpt;
    using Clock = std::chrono::steady_clock;
    constexpr auto model = workload::per_token<N>();
    std::array<Layer, N> layers{};
    std::array<Action, N> actions{};
    if (scale_per_token(model, 4096, 1, layers) != Status::ok) {
        return false;
    }
    const Problem problem{layers, 24 * GiB, workload::fixed_bytes};
    Workspace workspace(65536);
    const auto baseline = solve_full(problem, actions);
    const auto exact = solve_exact(problem, actions, workspace);
    if (!baseline || !exact || exact.metrics.step_ns > baseline.metrics.step_ns) {
        return false;
    }

    constexpr std::size_t repeats = 101;
    std::array<double, repeats> times{};
    for (auto& sample : times) {
        const auto start = Clock::now();
        const auto result = solve_exact(problem, actions, workspace);
        const auto stop = Clock::now();
        if (!result || result.metrics != exact.metrics) {
            return false;
        }
        sample = std::chrono::duration<double, std::milli>(stop - start).count();
    }
    std::sort(times.begin(), times.end());
    const auto median = times[repeats / 2];
    const auto total_ms = std::accumulate(times.begin(), times.end(), 0.0);
    const auto& metrics = exact.metrics;
    const double speedup = static_cast<double>(baseline.metrics.step_ns)
                         / static_cast<double>(metrics.step_ns);
    std::cout << std::fixed << std::setprecision(3)
              << "layers=" << N << " median_ms=" << median
              << " solves_per_s=" << 1000.0 * repeats / total_ms
              << " full_ms=" << static_cast<double>(baseline.metrics.step_ns) / 1e6
              << " optimal_ms=" << static_cast<double>(metrics.step_ns) / 1e6
              << " speedup=" << speedup << "x"
              << " peak_GiB=" << static_cast<double>(metrics.peak_gpu_bytes) / GiB
              << " replay_pct=" << metrics.recomputation_overhead_percent()
              << " states=" << workspace.states_used()
              << " keep=" << std::count(actions.begin(), actions.end(), Action::KeepInVram)
              << " offload=" << std::count(actions.begin(), actions.end(), Action::OffloadToHost)
              << " recompute=" << std::count(actions.begin(), actions.end(), Action::Recompute)
              << '\n';
    return true;
}

} // namespace

int main() {
    if (!measure<40>() || !measure<80>()) {
        std::cerr << "Benchmark plan failed validation\n";
        return 1;
    }
}
