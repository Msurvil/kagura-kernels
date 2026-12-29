#include "mxfp4/selector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

using namespace mxfp4;

namespace {

std::vector<Candidate> calibration() {
    std::mt19937 random(20261229);
    auto uniform = [&] { return static_cast<double>(random()) * 0x1p-32; };
    // Three expert widths, with more layers at the middle width.
    constexpr std::array<std::uint64_t, 4> mib{8, 12, 16, 12};
    std::vector<Candidate> model;
    model.reserve(40 * 128);
    for (std::uint32_t layer = 0; layer < 40; ++layer) {
        const auto start = model.size();
        const auto cost = mib[layer % mib.size()] << 20;
        const double sensitivity = 0.5 + uniform();
        double mass = 0;
        for (std::uint32_t id = 0; id < 128; ++id) {
            const auto rank = (id * 73 + layer * 17) % 128;
            const double frequency = (0.75 + 0.5 * uniform()) / (6 + rank);
            mass += frequency;
            const auto error = uniform();
            const double delta = sensitivity * (0.001 + 0.025 * error * error);
            const double sigma = 0.03 * delta;
            model.push_back({layer, id, frequency, delta, cost, sigma * sigma});
        }
        for (auto i = start; i < model.size(); ++i) model[i].p /= mass;
    }
    return model;
}

double latency(UpgradeSelector& selector, Strategy strategy, std::uint64_t budget) {
    using clock = std::chrono::steady_clock;
    std::array<double, 7> samples{};
    (void)selector.select(strategy, budget);
    for (auto& ms : samples) {
        const auto start = clock::now();
        (void)selector.select(strategy, budget);
        ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main() {
    const auto model = calibration();
    UpgradeSelector selector(model);
    selector.prepare_exact(16 * gib);
    constexpr Drift drift{8, 9187, .1, .1};
    constexpr std::array<std::string_view, 4> names{"routing", "kld", "gradient", "exact"};
    std::cout << "budget_gib,strategy,count,spent_gib,median_ms,mcandidates_s,kl_reduction,"
                 "kl_per_gib,mean_jaccard,min_jaccard,worst_regret\n"
              << std::fixed << std::setprecision(6);
    for (std::uint64_t size = 1; size <= 16; ++size) {
        const auto budget = size * gib;
        const auto rows = selector.compare(budget);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            const auto ms = latency(selector, row.strategy, budget);
            const auto stability = selector.analyze(row.strategy, budget, drift);
            if (row.bytes > budget || row.kl_reduction > rows.back().kl_reduction + 1e-12) {
                std::cerr << "Inconsistent selection at " << size << " GiB\n";
                return 1;
            }
            std::cout << size << ',' << names[i] << ',' << row.count << ','
                      << static_cast<double>(row.bytes) / gib << ',' << ms << ','
                      << static_cast<double>(model.size()) / (1000 * ms) << ','
                      << row.kl_reduction << ',' << row.kl_per_gib << ','
                      << stability.mean_jaccard << ',' << stability.min_jaccard << ','
                      << stability.worst_regret << '\n';
        }
        std::cout.flush();
    }
}
