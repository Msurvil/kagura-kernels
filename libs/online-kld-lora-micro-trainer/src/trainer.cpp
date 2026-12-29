#include "math.hpp"

#include <algorithm>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace kld_lora {
namespace {
using In = std::span<const double>;
using Out = std::span<double>;
using Count = std::uint64_t;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

Count add(Count x, Count y) {
    if (x > std::numeric_limits<Count>::max() - y) throw std::overflow_error("size sum");
    return x + y;
}

Count mul(Count x, Count y) {
    if (y && x > std::numeric_limits<Count>::max() / y) throw std::overflow_error("size product");
    return x * y;
}

template<Loss L>
void evaluate(Distillation d, In logits, Teacher teacher, Out losses, Out grad) {
    // Reuse the token -> compact slot map. No dense teacher probabilities.
    std::vector<int> index(d.vocab, -1);
    const std::size_t omitted = d.vocab - top_k;
    for (int row = 0; row < d.rows; ++row) {
        const auto start = static_cast<std::size_t>(row) * top_k;
        const auto ids = teacher.ids.subspan(start, top_k);
        const auto probs = teacher.probs.subspan(start, top_k);
        const double tail = teacher.tail[row];
        require(std::isfinite(tail) && tail >= 0 && (omitted || tail == 0), "invalid tail");
        const double count = static_cast<double>(omitted);
        const double other = omitted ? detail::support<L>(tail / count) : 0;
        double mass = other * count;
        for (int j = 0; j < top_k; ++j) {
            const int id = ids[j];
            require(id >= 0 && id < d.vocab && index[id] == -1, "invalid or duplicate id");
            require(std::isfinite(probs[j]) && probs[j] >= 0, "invalid probability");
            index[id] = j;
            mass += detail::support<L>(probs[j]);
        }
        require(std::abs(mass - 1.0) < 1e-5, "teacher row must sum to one");
        const auto offset = static_cast<std::size_t>(row) * d.vocab;
        const auto z = logits.subspan(offset, d.vocab);
        auto g = grad.subspan(offset, d.vocab);
        const double maximum = *std::max_element(z.begin(), z.end());
        double sum = 0;
        for (double value : z) {
            require(std::isfinite(value), "non-finite logit");
            sum += std::exp(detail::shifted(value, maximum, d.temperature));
        }
        const double log_sum = std::log(sum);
        double loss = 0, center = 0;
        for (int i = 0; i < d.vocab; ++i) {
            const int j = index[i];
            const double q = (j < 0 ? other : detail::support<L>(probs[j])) / mass;
            const double lp = detail::shifted(z[i], maximum, d.temperature) - log_sum;
            const double p = std::exp(lp);
            const auto part = detail::term<L>(p, lp, q);
            loss += part.loss;
            center += part.score;
            g[i] = L == Loss::ForwardKL ? p - q : part.score;
        }
        for (int i = 0; i < d.vocab; ++i) {
            if constexpr (L != Loss::ForwardKL) {
                const double lp = detail::shifted(z[i], maximum, d.temperature) - log_sum;
                g[i] -= std::exp(lp) * center;
            }
            g[i] = std::clamp(g[i] / d.temperature, -DBL_MAX, DBL_MAX);
        }
        losses[row] = std::clamp(loss, 0.0, DBL_MAX);
        for (int id : ids) index[id] = -1;
    }
}

void check_lora(LoRA s, In x, In w, In adapters, In y, In hidden) {
    detail::validate(s);
    const std::size_t rows = s.rows;
    require(x.size() == rows * s.inputs && w.size() == std::size_t(s.outputs) * s.inputs &&
            adapters.size() == s.parameters() && y.size() == rows * s.outputs &&
            hidden.size() == rows * s.rank, "LoRA buffer size");
}
} // namespace

void detail::validate(Distillation d) {
    require(d.rows > 0 && d.vocab >= top_k && std::isfinite(d.temperature) &&
            d.temperature > 0, "invalid distillation shape or temperature");
    require(d.loss == Loss::ForwardKL || d.loss == Loss::ReverseKL || d.loss == Loss::JSD,
            "invalid loss");
}

void distill(Distillation d, In logits, Teacher teacher, Out losses, Out d_logits) {
    detail::validate(d);
    const std::size_t rows = d.rows;
    require(logits.size() == rows * d.vocab && d_logits.size() == logits.size() &&
            losses.size() == rows && teacher.ids.size() == rows * top_k &&
            teacher.probs.size() == rows * top_k && teacher.tail.size() == rows,
            "distillation buffer size");
    switch (d.loss) {
    case Loss::ForwardKL: return evaluate<Loss::ForwardKL>(d, logits, teacher, losses, d_logits);
    case Loss::ReverseKL: return evaluate<Loss::ReverseKL>(d, logits, teacher, losses, d_logits);
    case Loss::JSD: return evaluate<Loss::JSD>(d, logits, teacher, losses, d_logits);
    }
}

void detail::validate(LoRA s) {
    require(s.rows > 0 && s.inputs > 0 && s.outputs > 0 && s.rank >= 8 && s.rank <= 64 &&
            std::isfinite(s.scale), "invalid LoRA dimensions or scale");
}

std::size_t LoRA::parameters() const {
    detail::validate(*this);
    return (std::size_t(inputs) + outputs) * rank;
}

void forward(LoRA s, In x, In w, In adapters, Out y, Out hidden) {
    check_lora(s, x, w, adapters, y, hidden);
    const std::size_t n = s.inputs, o = s.outputs, r = s.rank;
    const auto b = adapters.subspan(r * n);
    for (int t = 0; t < s.rows; ++t) {
        for (std::size_t k = 0; k < r; ++k) {
            double h = 0;
            for (std::size_t i = 0; i < n; ++i) h += x[t*n+i] * adapters[k*n+i];
            hidden[t*r+k] = h;
        }
        for (std::size_t j = 0; j < o; ++j) {
            double base = 0, delta = 0;
            for (std::size_t i = 0; i < n; ++i) base += x[t*n+i] * w[j*n+i];
            for (std::size_t k = 0; k < r; ++k) delta += hidden[t*r+k] * b[j*r+k];
            y[t*o+j] = base + s.scale * delta;
        }
    }
}

void backward(LoRA s, In x, In w, In adapters, In hidden, In dy, Out grad, Out dx,
              bool accumulate) {
    check_lora(s, x, w, adapters, dy, hidden);
    require(grad.size() == adapters.size() && dx.size() == x.size(), "LoRA gradient size");
    const std::size_t n = s.inputs, o = s.outputs, r = s.rank;
    const auto b = adapters.subspan(r * n);
    auto db = grad.subspan(r * n);
    if (!accumulate) std::fill(grad.begin(), grad.end(), 0);
    std::fill(dx.begin(), dx.end(), 0);
    std::vector<double> dh(r);
    for (int t = 0; t < s.rows; ++t) {
        std::fill(dh.begin(), dh.end(), 0);
        for (std::size_t j = 0; j < o; ++j) {
            const double g = dy[t*o+j];
            for (std::size_t k = 0; k < r; ++k) {
                db[j*r+k] += s.scale * g * hidden[t*r+k];
                dh[k] += s.scale * g * b[j*r+k];
            }
            for (std::size_t i = 0; i < n; ++i) dx[t*n+i] += g * w[j*n+i];
        }
        for (std::size_t k = 0; k < r; ++k) {
            for (std::size_t i = 0; i < n; ++i) {
                grad[k*n+i] += dh[k] * x[t*n+i];
                dx[t*n+i] += dh[k] * adapters[k*n+i];
            }
        }
    }
}

double learning_rate(const AdamW& a, int step) {
    require(step > 0 && a.total_steps > 0 && a.warmup_steps >= 0 &&
            a.warmup_steps <= a.total_steps && std::isfinite(a.peak_lr) &&
            a.min_lr >= 0 && a.min_lr <= a.peak_lr, "invalid learning rate schedule");
    if (step <= a.warmup_steps) return a.peak_lr * (double(step) / a.warmup_steps);
    const int peak = std::max(1, a.warmup_steps);
    if (step <= peak) return a.peak_lr;
    if (step >= a.total_steps) return a.min_lr;
    const double progress = double(step - peak) / (a.total_steps - peak);
    return a.min_lr + (a.peak_lr - a.min_lr) * 0.5 * (1 + std::cos(std::numbers::pi * progress));
}

detail::Update detail::prepare(const AdamW& a, int step, double scale) {
    require(a.beta1 >= 0 && a.beta1 < 1 && a.beta2 >= 0 && a.beta2 < 1 &&
            std::isfinite(a.epsilon) && a.epsilon > 0 &&
            std::isfinite(a.weight_decay) && a.weight_decay >= 0 &&
            std::isfinite(a.max_grad_norm) && a.max_grad_norm >= 0 &&
            std::isfinite(scale) && scale > 0, "invalid AdamW settings");
    return {learning_rate(a, step), a.beta1, a.beta2, 1 - std::pow(a.beta1, step),
            1 - std::pow(a.beta2, step), a.epsilon, a.weight_decay, a.max_grad_norm, scale};
}

StepInfo adamw(const AdamW& opt, int step, Out params, In grad, Out m, Out v, double scale) {
    require(!params.empty() && params.size() == grad.size() && params.size() == m.size() &&
            params.size() == v.size(), "AdamW buffer size");
    const auto u = detail::prepare(opt, step, scale);
    // Scale before squaring so clipping still works on large FP64 gradients.
    double largest = 0;
    for (double g : grad) largest = std::max(largest, std::abs(g));
    double squares = 0;
    if (largest > 0) {
        for (double g : grad) {
            const double scaled = g / largest;
            squares += scaled * scaled;
        }
    }
    const double norm = (largest * scale) * std::sqrt(squares);
    const double clip = detail::clip_factor(u.limit, norm);
    for (std::size_t i = 0; i < params.size(); ++i)
        detail::update_one(u, clip, params[i], grad[i], m[i], v[i]);
    return {u.lr, norm, clip};
}

MemoryEstimate estimate_memory(MemoryPlan p) {
    require(p.layers && p.width && p.rank >= 8 && p.rank <= 64 && p.tokens &&
            p.vocab >= top_k && p.checkpoint_interval <= p.layers, "invalid memory plan");
    const auto frozen = mul(p.frozen_parameters, 4);
    const auto trainable = mul(32, mul(p.layers, mul(p.width, p.rank)));
    const auto segment = p.checkpoint_interval ? p.checkpoint_interval : p.layers;
    const auto checkpoints = p.checkpoint_interval ? 1 + (p.layers - 1) / segment : 0;
    const auto batch_bytes = mul(4, p.tokens);
    const auto saved = add(mul(checkpoints, p.width), mul(segment, add(p.width, p.rank)));
    const auto activations = mul(batch_bytes, saved);
    // Two live width buffers, dH, logits + d_logits, compact teacher and FP64 losses.
    const auto live = add(add(mul(2, p.width), p.rank), add(mul(2, p.vocab), 2 * top_k + 3));
    const auto workspace = add(mul(batch_bytes, live), norm_workspace_size * sizeof(double));
    const auto total = add(add(frozen, trainable), add(activations, add(workspace, p.reserve_bytes)));
    return {frozen, trainable, activations, workspace, total};
}
} // namespace kld_lora
