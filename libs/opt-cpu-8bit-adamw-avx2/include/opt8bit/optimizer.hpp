#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "opt8bit/bfloat16.hpp"
#include "opt8bit/quantization.hpp"

namespace opt8bit {

enum class Algorithm { adamw, lion };
enum class Rounding { nearest_even, stochastic };

struct Parameters {
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1.0e-8f;
    float weight_decay = 0.0f;
    float max_grad_norm = 0.0f; // Zero disables global L2 clipping.
};

struct Execution {
    std::size_t threads = 1; // Includes the caller.
    std::size_t chunk_blocks = 32;
    Rounding rounding = Rounding::nearest_even;
    std::uint64_t seed = 0;
};

class Optimizer {
public:
    Optimizer(std::size_t size, Algorithm algorithm, Parameters params = {}, Execution exec = {});
    ~Optimizer();
    Optimizer(const Optimizer&) = delete;
    Optimizer& operator=(const Optimizer&) = delete;

    // Synchronous. Supply finite host buffers of exactly size() elements.
    // Use disjoint spans or the same FP32 span for both inputs.
    void step(std::span<float> weights, std::span<const float> gradients, float learning_rate);
    void step(std::span<BFloat16> weights, std::span<const float> gradients, float learning_rate);

    std::size_t size() const noexcept;
    std::uint64_t steps() const noexcept;
    MomentView momentum() const noexcept;
    MomentView variance() const noexcept; // Empty for Lion.
    std::size_t code_bytes() const noexcept;
    std::size_t state_bytes() const noexcept; // Codes and FP32 scales.

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace opt8bit
