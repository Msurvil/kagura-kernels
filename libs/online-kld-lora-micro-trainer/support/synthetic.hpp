#pragma once

#include <kld_lora/trainer.hpp>
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace example {
using namespace kld_lora;
using Vector = std::vector<double>;

inline Vector samples(std::size_t count, unsigned seed, double amplitude) {
    std::mt19937 rng(seed);
    Vector data(count);
    for (double& value : data)
        value = (double(rng()) / rng.max() * 2 - 1) * amplitude;
    return data;
}

struct Targets {
    std::vector<int> ids;
    Vector probs, tail;

    Targets(int rows, int vocab) : ids(std::size_t(rows) * top_k), probs(ids.size()),
                                  tail(rows, std::min(0.25, 0.5 * (vocab - top_k) / vocab)) {
        std::mt19937 rng(413);
        std::vector<int> tokens(vocab);
        std::iota(tokens.begin(), tokens.end(), 0);
        for (int t = 0; t < rows; ++t) {
            // Partial shuffle with a fixed sequence across standard libraries.
            for (int i = 0; i < top_k; ++i) {
                std::swap(tokens[i], tokens[i + rng() % (vocab - i)]);
                const auto j = std::size_t(t) * top_k + i;
                ids[j] = tokens[i];
                probs[j] = (1 - tail[t]) * (96 - i) / (64.0 * 64.5);
            }
        }
    }

    Teacher view() const { return {ids, probs, tail}; }
};

inline constexpr LoRA convergence_shape{8, 16, 128, 8, 1.0};
inline constexpr int training_steps = 80;

inline AdamW schedule(int steps = training_steps) {
    AdamW a;
    a.peak_lr = 0.018;
    a.warmup_steps = 5;
    a.total_steps = steps;
    a.beta1 = 0.6;
    a.beta2 = 0.99;
    a.epsilon = 1e-5;
    a.weight_decay = 0.001;
    a.max_grad_norm = 0.02;
    return a;
}

struct Data {
    LoRA shape;
    Targets targets;
    Vector x, w, params;

    explicit Data(LoRA s) : shape(s), targets(s.rows, s.outputs),
        x(samples(std::size_t(s.rows) * s.inputs, 36, 0.08)),
        w(samples(std::size_t(s.outputs) * s.inputs, 37, 0.03)),
        params(samples(s.parameters(), 38, 0.15)) {
        for (int t = 0; t < s.rows; ++t)
            x[std::size_t(t) * s.inputs + t % s.inputs] += 1.0;
        for (int k = 0; k < s.rank; ++k)
            params[std::size_t(k) * s.inputs + k % s.inputs] += 0.8;
        std::fill(params.begin() + std::size_t(s.inputs) * s.rank, params.end(), 0.0);
    }
};

inline double mean(const Vector& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

struct CpuRun {
    Data data;
    Vector grad, m, v, dx, hidden, logits, dy, losses;

    explicit CpuRun(LoRA s) : data(s), grad(s.parameters()), m(grad.size()), v(grad.size()),
        dx(data.x.size()), hidden(std::size_t(s.rows) * s.rank),
        logits(std::size_t(s.rows) * s.outputs), dy(logits.size()), losses(s.rows) {}

    double evaluate(Loss loss) {
        const auto s = data.shape;
        forward(s, data.x, data.w, data.params, logits, hidden);
        distill({s.rows, s.outputs, loss}, logits, data.targets.view(), losses, dy);
        return mean(losses);
    }

    double step(Loss loss, const AdamW& a, int step_index) {
        const auto s = data.shape;
        const double value = evaluate(loss);
        backward(s, data.x, data.w, data.params, hidden, dy, grad, dx);
        adamw(a, step_index, data.params, grad, m, v, 1.0 / s.rows);
        return value;
    }
};
} // namespace example
