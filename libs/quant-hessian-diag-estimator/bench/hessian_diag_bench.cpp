#include "qhess/allocation.hpp"
#include "qhess/diagonal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <vector>

namespace {

constexpr std::uint32_t layers = 40;
constexpr std::uint32_t experts = 128;
constexpr std::size_t dimension = 2048;
constexpr std::size_t weight_count = layers * experts * dimension;
constexpr std::size_t probes = 4;
constexpr std::array curvature{0.5, 1.0, 1.5, 1.0};
constexpr std::size_t input_rows = 1024;
constexpr std::uint64_t seed = 1234567;

struct Workload {
    std::vector<double> weights;
    std::vector<double> inputs;
    std::vector<qhess::Expert> rows;
    qhess::InputDiagonal moments{dimension};
    qhess::Hutchinson probe{dimension};
    std::array<double, dimension> diagonal{};

    Workload() : weights(weight_count), inputs(input_rows * dimension), rows(layers * experts) {
        std::mt19937_64 rng(seed);
        auto value = [&] { return static_cast<double>(rng() >> 11) * 0x1p-52 - 1.0; };
        std::generate(weights.begin(), weights.end(), value);
        std::generate(inputs.begin(), inputs.end(), value);
    }

    double run() {
        const auto start = std::chrono::steady_clock::now();
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            for (std::uint32_t expert = 0; expert < experts; ++expert) {
                const std::size_t index = layer * experts + expert;
                moments.reset();
                for (std::size_t t = 0; t < curvature.size(); ++t) {
                    const auto row = (index + t * 131) % input_rows;
                    moments.observe(std::span(inputs).subspan(row * dimension, dimension), curvature[t]);
                }

                // Add a positive definite coupling between adjacent pairs to the
                // measured input diagonal. Each pair has off-diagonal entry 1/8.
                const auto h = moments.diagonal();
                probe.estimate(diagonal, probes, seed + index, [h](auto z, auto hz) {
                    for (std::size_t i = 0; i < dimension; ++i) {
                        hz[i] = (h[i] + 0.25) * z[i] + 0.125 * z[i ^ 1U];
                    }
                });
                qhess::regularize(diagonal);
                const auto w = std::span(weights).subspan(index * dimension, dimension);
                rows[index] = {layer, expert, qhess::estimate_sensitivity(w, diagonal, {}, 128)};
            }
        }
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    double checksum() const {
        const qhess::AllocationTable table(rows);
        double sum = 0;
        for (const auto& layer : table.layers()) {
            for (double value : layer.sensitivity.error) {
                sum += value;
            }
        }
        return sum;
    }
};

} // namespace

int main() {
    Workload workload;
    workload.run();
    const double reference = workload.checksum();
    std::array<double, 3> times{};
    for (auto& ms : times) {
        ms = workload.run();
        if (!(ms > 0 && reference > 0 && std::isfinite(reference) && workload.checksum() == reference)) {
            std::cerr << "Invalid timing or inconsistent sensitivity checksum\n";
            return 1;
        }
    }
    std::sort(times.begin(), times.end());
    const double median = times[times.size() / 2];
    std::cout << layers << " layers x " << experts << " experts, D=" << dimension
              << ", " << weight_count << " weights, " << curvature.size() << " samples, "
              << probes << " probes, seed=" << seed << '\n'
              << std::fixed << std::setprecision(3)
              << "Median of " << times.size() << " runs after warmup: " << median << " ms, "
              << static_cast<double>(weight_count) / (1000.0 * median) << " Mweights/s\n"
              << "Checksum: " << std::setprecision(9) << reference << '\n';
}
