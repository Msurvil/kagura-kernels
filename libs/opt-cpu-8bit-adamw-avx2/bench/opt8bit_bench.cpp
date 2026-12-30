#include "opt8bit/optimizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

constexpr std::size_t count = 32ull * 1024 * 1024;
constexpr int warmup = 2;
constexpr int samples = 5;

void measure(opt8bit::Algorithm algorithm, std::size_t threads, const std::vector<float>& g) {
    const bool adam = algorithm == opt8bit::Algorithm::adamw;
    const opt8bit::Parameters params{.beta2 = adam ? 0.999f : 0.99f, .weight_decay = 0.01f};
    opt8bit::Optimizer optimizer(count, algorithm, params, {.threads = threads});
    std::vector<float> weights(count, 0.25f);
    for (int i = 0; i < warmup; ++i) {
        optimizer.step(weights, g, 0.001f);
    }

    std::array<double, samples> elapsed{};
    for (auto& seconds : elapsed) {
        const auto start = std::chrono::steady_clock::now();
        optimizer.step(weights, g, 0.001f);
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(elapsed.begin(), elapsed.end());
    const double median = elapsed[samples / 2];
    const auto state = optimizer.state_bytes();
    // Logical bytes: read gradients once, read and write weights and both state arrays.
    const auto traffic = 3 * sizeof(float) * count + 2 * state;
    double checksum = 0;
    for (std::size_t i = 0; i < count; i += 997) {
        checksum += weights[i];
    }
    std::cout << (adam ? "AdamW-8bit" : "Lion-8bit ") << "  " << threads << "T  "
              << std::fixed << std::setprecision(2)
              << median * 1e3 << " ms  " << count / median / 1e6 << " Mparams/s  "
              << traffic / median / 1e9 << " GB/s  "
              << optimizer.code_bytes() << " code bytes  " << state << " state bytes  "
              << std::setprecision(6) << "check=" << checksum << std::endl;
}

} // namespace

int main() {
    std::cout << count << " FP32 weights, " << warmup << " warmups, median of "
              << samples << " steps, 32 blocks/chunk\n";
    std::vector<float> gradients(count);
    std::uint32_t state = 1447;
    for (auto& g : gradients) {
        state = state * 1664525u + 1013904223u;
        g = static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
    for (auto algorithm : {opt8bit::Algorithm::adamw, opt8bit::Algorithm::lion}) {
        for (auto threads : {1u, 4u}) {
            measure(algorithm, threads, gradients);
        }
    }
}
