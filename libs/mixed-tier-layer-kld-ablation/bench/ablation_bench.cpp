#include "mixed_tier/ablation.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace mixed_tier_layer_kld;

int main() {
    std::mt19937_64 generator(20261229ULL);
    std::uniform_real_distribution<double> noise(0.0, 0.002);
    std::vector<LayerRecord> records;
    records.reserve(40);
    const std::array<std::uint64_t, 4> bytes{8192, 6144, 4096, 2048};
    const std::array<const char*, 4> names{"High", "Mid", "Low", "Ultra"};
    for (std::size_t layer = 0; layer < 40; ++layer) {
        std::vector<PrecisionOption> options;
        options.reserve(4);
        const double location_weight = 1.0 + (layer < 4 || layer >= 36 ? 1.8 : 0.35);
        for (std::size_t precision = 0; precision < 4; ++precision) {
            const double kld = (0.002 + 0.006 * static_cast<double>(precision)) * location_weight + noise(generator);
            options.push_back(PrecisionOption{names[precision],
                Measurement{kld, kld * 0.45, kld * 0.7, bytes[precision]}});
        }
        records.push_back(LayerRecord{layer, std::move(options)});
    }
    const AblationTable table{std::move(records)};
    const auto start = std::chrono::steady_clock::now();
    const auto frontier = exact_pareto_frontier(table, 1024);
    const auto stop = std::chrono::steady_clock::now();
    const double latency_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    std::vector<PromptSensitivity> prompts;
    for (std::size_t prompt = 0; prompt < 4; ++prompt) {
        PromptSensitivity sensitivity;
        sensitivity.additive_kld.resize(40);
        for (std::size_t layer = 0; layer < 40; ++layer) {
            sensitivity.additive_kld[layer] = (layer < 4 || layer >= 36 ? 2.0 : 0.4) +
                                              noise(generator);
        }
        prompts.push_back(std::move(sensitivity));
    }
    const auto ranking = rank_sensitivity(prompts, 40);
    std::cout << std::fixed << std::setprecision(3)
              << "solve_latency_ms=" << latency_ms << '\n'
              << "top10_sensitive_layers=";
    for (std::size_t index = 0; index < 10; ++index) {
        if (index != 0U) std::cout << ',';
        std::cout << ranking.order[index];
    }
    std::cout << '\n' << "pareto_curve=";
    for (std::size_t index = 0; index < frontier.size(); ++index) {
        if (index != 0U) std::cout << ';';
        std::cout << frontier[index].total_bytes << ':' << frontier[index].total_kld;
    }
    std::cout << '\n';
    return 0;
}
