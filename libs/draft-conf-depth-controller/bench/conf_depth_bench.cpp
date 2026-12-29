#include "workload.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>

namespace {

double decision_latency(double& checksum) {
    using Clock = std::chrono::steady_clock;
    workload::Generator generator(workload::seed);
    std::array<workload::Trace, 256> traces{};
    for (std::size_t i = 0; i < traces.size(); ++i) {
        traces[i] = generator.next(workload::domains[i % workload::domains.size()]);
    }

    conf_depth::Controller controller;
    std::array<double, 7> timings{};
    for (auto& timing : timings) {
        std::uint64_t steps = 0;
        double sum = 0.0;
        const auto start = Clock::now();
        for (int pass = 0; pass < 256; ++pass) {
            for (const auto& trace : traces) {
                controller.reset();
                for (const auto& proposal : trace) {
                    const auto decision = controller.step(proposal.top);
                    if (!decision) {
                        throw std::logic_error("invalid latency sample");
                    }
                    ++steps;
                    sum += decision->utility + decision->features.entropy;
                    if (decision->stop()) {
                        break;
                    }
                }
            }
        }
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start);
        timing = elapsed.count() / static_cast<double>(steps);
        checksum += sum;
    }
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2];
}

}  // namespace

int main() {
    constexpr int blocks_per_domain = 20000;
    const auto result = workload::replay(blocks_per_domain);
    const double rate = result.adaptive.tokens_per_second();
    double checksum = 0.0;
    const double latency = decision_latency(checksum);
    const auto blocks = blocks_per_domain * workload::domains.size();

    std::cout << std::fixed << std::setprecision(2)
              << "Synthetic code, math, prose | seed " << workload::seed
              << " | " << blocks << " blocks | " << result.observations << " labels\n"
              << "Decision latency (median) " << latency << " ns/step | checksum " << checksum << '\n'
              << "ECE before " << result.raw_ece * 100 << "% | after online adaptation "
              << result.online_ece * 100 << "%\n"
              << "Modeled throughput with realized prefix lengths\n"
              << "Adaptive (mean K " << static_cast<double>(result.adaptive.drafted) / blocks
              << ") " << rate << " tok/s\n";
    for (std::size_t i = 0; i < result.fixed.size(); ++i) {
        const double baseline = result.fixed[i].tokens_per_second();
        std::cout << "Fixed K=" << workload::fixed_depths[i] << "  " << baseline
                  << " tok/s | adaptive speedup " << std::setprecision(4) << rate / baseline
                  << "x\n" << std::setprecision(2);
    }
}
