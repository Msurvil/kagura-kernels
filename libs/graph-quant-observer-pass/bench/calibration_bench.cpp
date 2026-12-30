#include "graph_quant_observer/observer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>

namespace {

std::uint32_t next_random(std::uint32_t& state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

float round_nearest(float value) {
    return value >= 0.0F ? std::floor(value + 0.5F) : std::ceil(value - 0.5F);
}

float reconstruction_error(std::span<const float> values,
                           const graph_quant_observer::QuantizationParams& params) {
    float sum = 0.0F;
    for (const float value : values) {
        const float clamped = std::max(params.min_value, std::min(params.max_value, value));
        const float quantized = round_nearest(clamped / params.scale);
        const float reconstructed = quantized * params.scale;
        const float difference = value - reconstructed;
        sum += difference * difference;
    }
    return std::sqrt(sum / static_cast<float>(values.size()));
}

const char* observer_name(graph_quant_observer::ObserverKind kind) {
    switch (kind) {
    case graph_quant_observer::ObserverKind::Percentile:
        return "percentile";
    case graph_quant_observer::ObserverKind::Mse:
        return "mse";
    case graph_quant_observer::ObserverKind::MinMax:
    default:
        return "minmax";
    }
}

}  // namespace

int main() {
    using namespace graph_quant_observer;
    constexpr std::size_t sample_count = 1U << 16U;
    constexpr int iterations = 48;
    std::array<float, sample_count> values{};
    std::uint32_t seed = 0x12345678U;
    for (float& value : values) {
        const std::uint32_t random = next_random(seed);
        const float unit = static_cast<float>(random) /
                           static_cast<float>(std::numeric_limits<std::uint32_t>::max());
        value = (unit * 2.0F - 1.0F) * 3.0F;
    }

    std::cout << "graph-quant-observer calibration benchmark\n";
    std::cout << "samples=" << sample_count << " iterations=" << iterations
              << " seed=0x12345678\n";
    std::cout << std::fixed << std::setprecision(5);
    for (const ObserverKind kind : {ObserverKind::MinMax, ObserverKind::Percentile,
                                    ObserverKind::Mse}) {
        ObserverConfig config;
        config.kind = kind;
        config.percentile = 0.999F;
        config.reservoir_capacity = 8192;
        config.mse_candidates = 32;
        config.seed = 0x9e3779b9U;
        auto observer = make_observer(config);
        const auto begin = std::chrono::steady_clock::now();
        QuantizationParams params;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            observer->reset();
            observer->observe(values);
            params = observer->finalize();
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(end - begin).count();
        const double total_samples = static_cast<double>(sample_count) * iterations;
        const double throughput = total_samples / (elapsed_ms * 1000.0);
        const double latency_us = elapsed_ms * 1000.0 / static_cast<double>(iterations);
        const float rmse = reconstruction_error(values, params);
        const float ideal_scale = 3.0F / 127.0F;
        const float relative_scale_error = std::fabs(params.scale - ideal_scale) / ideal_scale;
        std::cout << observer_name(kind)
                  << " elapsed_ms=" << elapsed_ms
                  << " throughput_Msamples_s=" << throughput
                  << " latency_us_per_calibration=" << latency_us
                  << " scale=" << params.scale
                  << " relative_scale_error=" << relative_scale_error
                  << " reconstruction_rmse=" << rmse << '\n';
    }
    return 0;
}
