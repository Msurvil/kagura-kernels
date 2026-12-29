#include "route_drift/synthetic.hpp"

#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace route_drift {
namespace {

// Map 52 random fraction bits to (0,1], keeping log's argument positive.
constexpr double unit(std::uint64_t bits) noexcept {
    return 2.0 - std::bit_cast<double>(0x3ff0000000000000ULL | (bits >> 12));
}

class Gaussian {
public:
    explicit Gaussian(std::uint64_t seed) : random_(seed) {}

    double next() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double radius = std::sqrt(-2.0 * std::log(unit(random_())));
        const double angle = 2.0 * std::numbers::pi * unit(random_());
        spare_ = radius * std::sin(angle);
        has_spare_ = true;
        return radius * std::cos(angle);
    }

private:
    std::mt19937_64 random_;
    double spare_{};
    bool has_spare_{};
};

} // namespace

void generate_layer(std::uint64_t seed, std::size_t layer, std::size_t experts,
                    Perturbation p, std::span<float> baseline, std::span<float> quantized) {
    if (layer >= layer_count || experts == 0 || baseline.size() != quantized.size()
        || baseline.size() % experts != 0) {
        throw std::invalid_argument("invalid layer or logit dimensions");
    }
    if (!std::isfinite(p.noise_sigma) || p.noise_sigma < 0.0f
        || !std::isfinite(p.scale) || p.scale <= 0.0f
        || !std::isfinite(p.quantization_step) || p.quantization_step < 0.0f
        || (p.outlier && (p.outlier->channel >= experts || !std::isfinite(p.outlier->shift)))) {
        throw std::invalid_argument("invalid perturbation");
    }
    if (baseline.empty()) {
        return;
    }
    const std::less<const float*> before;
    if (before(baseline.data(), quantized.data() + quantized.size())
        && before(quantized.data(), baseline.data() + baseline.size())) {
        throw std::invalid_argument("synthetic output buffers overlap");
    }

    const auto stream = seed + 2 * static_cast<std::uint64_t>(layer);
    Gaussian gates(stream);
    Gaussian noise(stream + 1);
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        baseline[i] = static_cast<float>(gates.next());
        double changed = static_cast<double>(baseline[i]) * p.scale;
        if (p.noise_sigma > 0.0f) {
            changed += p.noise_sigma * noise.next();
        }
        if (p.outlier && i % experts == p.outlier->channel) {
            changed += p.outlier->shift;
        }
        if (p.quantization_step > 0.0f) {
            changed = std::round(changed / p.quantization_step) * p.quantization_step;
        }
        if (std::abs(changed) > std::numeric_limits<float>::max()) {
            throw std::overflow_error("synthetic logit overflow");
        }
        quantized[i] = static_cast<float>(changed);
    }
}

} // namespace route_drift
