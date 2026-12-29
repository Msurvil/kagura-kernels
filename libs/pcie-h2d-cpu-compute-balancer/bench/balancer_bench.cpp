#include <pcie_moe/simulation.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

namespace sim = pcie_moe::sim;
using pcie_moe::layer_count;

struct Frame {
    pcie_moe::Workload work;
    pcie_moe::Timings measured;
};

using Trace = std::array<Frame, sim::rounds * layer_count>;

void compare(sim::Scenario scenario, const char* name, Trace& trace) {
    pcie_moe::SplitBalancer ff;
    pcie_moe::SplitBalancer pi;
    std::array<double, 6> totals{};
    std::array<std::size_t, 3> settled{};
    double worst_after_nine = 0.0;
    for (std::size_t round = 0; round < sim::rounds; ++round) {
        const auto phase = round < sim::onset ? 0 : round < sim::recovery ? 1 : 2;
        const auto elapsed = round - (phase == 0 ? 0 : phase == 1 ? sim::onset : sim::recovery);
        for (std::size_t i = 0; i < layer_count; ++i) {
            const auto layer = sim::fixture(scenario, round, i);
            const auto work = layer.work;
            const double alpha_ff = ff.decide(i, work).alpha_ff;
            const double alpha_pi = pi.decide(i, work).alpha_pi;
            const auto t_ff = sim::execute(layer, alpha_ff);
            const auto t_pi = sim::execute(layer, alpha_pi);
            const auto best = sim::oracle(layer);
            totals[0] += sim::execute(layer, 0.0).makespan_ns();
            totals[1] += sim::execute(layer, 0.5).makespan_ns();
            totals[2] += sim::execute(layer, 1.0).makespan_ns();
            totals[3] += t_ff.makespan_ns();
            totals[4] += t_pi.makespan_ns();
            totals[5] += best.makespan_ns;

            // Both adaptive policies get the same relative timing errors,
            // applied to the service and lane durations of their own split.
            const auto index = round * layer_count + i;
            const auto seed = static_cast<std::uint32_t>(index);
            const auto measured = sim::noisy(t_pi, seed);
            trace[index] = {work, measured};
            if (!ff.observe(i, work, alpha_ff, sim::noisy(t_ff, seed)) ||
                !pi.observe(i, work, alpha_pi, measured)) {
                std::abort();
            }
            const double gap = t_pi.makespan_ns() / best.makespan_ns - 1.0;
            if (gap > 0.02) {
                settled[phase] = elapsed + 1;
            }
            if (elapsed >= 9) {
                worst_after_nine = std::max(worst_after_nine, gap);
            }
        }
    }
    std::printf("%-10s", name);
    for (const double total : totals) {
        std::printf(" %9.3f", total / (1e6 * sim::rounds));
    }
    std::printf(" %7.3f%%    %zu/%zu/%zu      %6.3f%%\n",
                100.0 * (totals[4] / totals[5] - 1.0),
                settled[0], settled[1], settled[2], 100.0 * worst_after_nine);
}

double replay(const Trace& trace) {
    pcie_moe::SplitBalancer pi;
    double checksum = 0.0;
    for (std::size_t index = 0; index < trace.size(); ++index) {
        const auto& frame = trace[index];
        const auto layer = index % layer_count;
        const auto decision = pi.decide(layer, frame.work);
        if (!pi.observe(layer, frame.work, decision.alpha_pi, frame.measured)) {
            std::abort();
        }
        checksum += decision.alpha_pi;
    }
    return checksum;
}

void measure(const Trace& trace) {
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t repeats = 32;
    std::array<double, 31> samples{};
    double checksum = ::replay(trace);
    for (double& ns : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            checksum += ::replay(trace);
        }
        const auto duration = std::chrono::duration<double, std::nano>(Clock::now() - start);
        ns = duration.count() / (repeats * trace.size());
    }
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    std::printf("Combined trace, %zu timed decide + observe pairs, checksum %.9f\n",
                samples.size() * repeats * trace.size(), checksum);
    std::printf("Median %.2f ns/pair, p95 %.2f ns/pair (batch means), %.2f million pairs/s\n",
                median, samples[29], 1000.0 / median);
}

} // namespace

int main() {
    Trace trace{};
    std::puts("Mean simulated ms/round over 64 rounds, 40 layers. CPU share shown for fixed splits.");
    std::puts("Settling counts are cold/onset/recovery. Worst gap covers each phase from offset 9.");
    std::puts("Scenario          0%       50%      100%        FF        PI    Oracle   PI gap   Settle      Worst");
    ::compare(sim::Scenario::steady, "Steady", trace);
    ::compare(sim::Scenario::dma, "DMA", trace);
    ::compare(sim::Scenario::thermal, "Thermal", trace);
    ::compare(sim::Scenario::combined, "Combined", trace);
    ::measure(trace);
}
