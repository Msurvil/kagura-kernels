#include "support.hpp"

namespace test {

constexpr std::size_t features = 263, samples = 640;
constexpr int iterations = 160;

class Logistic {
    std::vector<float> x_;
    std::array<float, samples> label_{};

    double predict(std::size_t row, std::span<const float> weights) const {
        double sum = 0;
        for (std::size_t i = 0; i < features; ++i) {
            sum += static_cast<double>(x_[row * features + i]) * weights[i];
        }
        return sum;
    }

public:
    Logistic() : x_(samples * features) {
        test::fill(x_, 84317);
        std::array<float, features> truth{};
        test::fill(truth, 7581);
        test::fill(label_, 6911);
        for (auto& w : truth) {
            w *= 0.45f;
        }
        for (std::size_t j = 0; j < samples; ++j) {
            const double probability = 1 / (1 + std::exp(-this->predict(j, truth)));
            label_[j] = (1 + label_[j]) * 0.5 < probability ? 1.0f : 0.0f;
        }
    }

    double evaluate(std::span<const float> weights, std::span<float> gradient) const {
        constexpr double penalty = 0.02;
        std::array<double, features> total{};
        double objective = 0;
        for (std::size_t j = 0; j < samples; ++j) {
            const double score = this->predict(j, weights);
            const double residual = 1 / (1 + std::exp(-score)) - label_[j];
            objective += std::max(score, 0.0) - label_[j] * score + std::log1p(std::exp(-std::abs(score)));
            for (std::size_t i = 0; i < features; ++i) {
                total[i] += residual * x_[j * features + i];
            }
        }
        objective /= samples;
        for (std::size_t i = 0; i < features; ++i) {
            objective += 0.5 * penalty * weights[i] * weights[i];
            gradient[i] = static_cast<float>(total[i] / samples + penalty * weights[i]);
        }
        return objective;
    }
};

void train(opt8bit::Algorithm algorithm) {
    const bool adam = algorithm == opt8bit::Algorithm::adamw;
    const opt8bit::Parameters p{.beta2 = adam ? 0.99f : 0.98f, .weight_decay = 0.01f,
                                .max_grad_norm = 0.1f};
    opt8bit::Reference reference(features, algorithm, p);
    opt8bit::Optimizer quantized(features, algorithm, p);
    const Logistic problem;
    std::array<float, features> a{}, b{}, g{};
    const auto initial = problem.evaluate(a, g);
    for (int step = 0; step < iterations; ++step) {
        const float lr = (adam ? 0.04f : 0.018f) * (iterations - step) / iterations;
        problem.evaluate(a, g);
        reference.step(a, g, lr);
        problem.evaluate(b, g);
        quantized.step(b, g, lr);
    }
    const auto fp = problem.evaluate(a, g);
    const auto low = problem.evaluate(b, g);
    std::printf("%s logistic initial=%.9g fp32=%.9g 8bit=%.9g\n",
                adam ? "AdamW" : "Lion", initial, fp, low);
    std::fflush(stdout);
    CHECK(fp < initial * 0.8);
    CHECK(low < initial * 0.8);
    CHECK(std::abs(fp - low) < 1e-6);
}

} // namespace test

int main() {
    for (auto algorithm : test::algorithms) {
        test::train(algorithm);
    }
}
