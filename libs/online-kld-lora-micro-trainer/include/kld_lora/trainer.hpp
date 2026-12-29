#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace kld_lora {

inline constexpr int top_k = 64;
enum class Loss { ForwardKL, ReverseKL, JSD };

struct Distillation {
    int rows;
    int vocab;
    Loss loss;
    double temperature = 1.0;
};

struct Teacher {
    std::span<const int> ids;       // [rows, 64], distinct within each row
    std::span<const double> probs;  // [rows, 64]
    std::span<const double> tail;   // [rows], mass shared uniformly by omitted tokens
};

// All arrays are contiguous, row-major and non-overlapping. Losses are per row.
// d_logits differentiates the SUM of row losses, with no implicit T^2 factor.
void distill(Distillation d, std::span<const double> logits, Teacher teacher,
             std::span<double> losses, std::span<double> d_logits);

struct LoRA {
    int rows;
    int inputs;
    int outputs;
    int rank;
    double scale = 1.0;

    std::size_t parameters() const;
};

// Frozen W[outputs, inputs]. Pack A[rank, inputs] then B[outputs, rank]
// contiguously in parameters, gradients and both moment arrays.
void forward(LoRA s, std::span<const double> x, std::span<const double> w,
             std::span<const double> adapters, std::span<double> y,
             std::span<double> hidden); // hidden = X A^T [rows, rank]

void backward(LoRA s, std::span<const double> x, std::span<const double> w,
              std::span<const double> adapters, std::span<const double> hidden,
              std::span<const double> dy, std::span<double> grad,
              std::span<double> dx, bool accumulate = false); // accumulate only dA, dB

struct AdamW {
    double peak_lr = 1e-3;
    double min_lr = 0;
    int warmup_steps = 0;
    int total_steps = 1000;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weight_decay = 0.01;
    double max_grad_norm = 1.0; // 0 disables clipping
};

struct StepInfo {
    double lr;
    double norm; // after gradient_scale, before global clipping
    double clip;
};

double learning_rate(const AdamW& opt, int step); // one-based
StepInfo adamw(const AdamW& opt, int step, std::span<double> params,
               std::span<const double> grad, std::span<double> m, std::span<double> v,
               double gradient_scale = 1.0);

inline constexpr std::uint64_t gib = 1ULL << 30;
inline constexpr std::size_t norm_workspace_size = 256; // number of doubles

// FP32 stack of square LoRA layers. Frozen count includes the output head.
// interval = 0 stores all activations. Positive intervals recompute one segment.
struct MemoryPlan {
    std::uint64_t frozen_parameters;
    std::uint64_t layers;
    std::uint64_t width;
    std::uint64_t rank;
    std::uint64_t tokens;
    std::uint64_t vocab;
    std::uint64_t checkpoint_interval;
    std::uint64_t reserve_bytes = gib;
};

struct MemoryEstimate {
    std::uint64_t frozen;
    std::uint64_t trainable; // adapters, gradients and two moments
    std::uint64_t activations;
    std::uint64_t workspace;
    std::uint64_t total; // includes reserve
    bool fits(std::uint64_t budget = 24 * gib) const { return total < budget; }
};

MemoryEstimate estimate_memory(MemoryPlan plan);

} // namespace kld_lora
