#pragma once

#include "opt8bit/optimizer.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace opt8bit::detail {

inline Algorithm validate(Algorithm algorithm, const Parameters& p) {
    if ((algorithm != Algorithm::adamw && algorithm != Algorithm::lion) ||
        !(p.beta1 >= 0 && p.beta1 < 1 && p.beta2 >= 0 && p.beta2 < 1) ||
        !(p.epsilon > 0 && std::isfinite(p.epsilon)) ||
        !(p.weight_decay >= 0 && std::isfinite(p.weight_decay)) ||
        !(p.max_grad_norm >= 0 && std::isfinite(p.max_grad_norm))) {
        throw std::invalid_argument("invalid optimizer parameters");
    }
    return algorithm;
}

struct Factors {
    float lr, decay, clip, correction1, correction2;
};

// Fixed input order keeps the global norm independent of worker scheduling.
template<class Weight>
inline Factors prepare(std::size_t n, std::span<Weight> weights, std::span<const float> g,
                       float lr, Algorithm algorithm, const Parameters& p, std::uint64_t steps) {
    if (weights.size() != n || g.size() != n || !(lr >= 0 && std::isfinite(lr))) {
        throw std::invalid_argument("invalid buffer size or learning rate");
    }
    // Shifted aliases would let one worker overwrite another worker's gradients.
    const std::less<const void*> before;
    const bool in_place = sizeof(Weight) == sizeof(float) &&
                          static_cast<const void*>(weights.data()) == g.data();
    if (n && !in_place && before(weights.data(), g.data() + n) &&
        before(g.data(), weights.data() + n)) {
        throw std::invalid_argument("partially overlapping weight and gradient buffers");
    }
    if (steps == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("step counter exhausted");
    }
    Factors f{lr, 1.0f - lr * p.weight_decay, 1.0f, 1.0f, 1.0f};
    if (p.max_grad_norm > 0) {
        double squares = 0;
        for (double value : g) {
            squares += value * value;
        }
        const double norm = std::sqrt(squares);
        if (norm > p.max_grad_norm) {
            f.clip = static_cast<float>(p.max_grad_norm / norm);
        }
    }
    if (algorithm == Algorithm::adamw) {
        const double t = static_cast<double>(steps + 1);
        f.correction1 = static_cast<float>(1.0 / (1.0 - std::pow(p.beta1, t)));
        f.correction2 = static_cast<float>(1.0 / (1.0 - std::pow(p.beta2, t)));
    }
    return f;
}

struct State {
    std::uint8_t* codes;
    float* scales;
};

struct Job {
    const Parameters& params;
    Factors factors;
    const float* gradients;
    std::size_t size;
    State m, v;
    Rounding rounding;
    std::uint64_t random_key;
};

using Kernel = void (*)(const Job&, void*, std::size_t, std::size_t) noexcept;
Kernel kernel(Algorithm algorithm, bool bf16) noexcept;

} // namespace opt8bit::detail
