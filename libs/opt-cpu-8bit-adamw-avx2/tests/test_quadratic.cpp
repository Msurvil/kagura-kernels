#include "support.hpp"

namespace test {

constexpr std::size_t dimensions = 1025;
constexpr int iterations = 600;

struct Objective {
    std::array<float, dimensions> curvature{};

    Objective() {
        // Permute the spectrum to put widely different curvatures in the same block.
        for (std::size_t i = 0; i < dimensions; ++i) {
            const auto position = (73 * i) % dimensions;
            curvature[i] = static_cast<float>(std::pow(10.0, -4.0 * position / (dimensions - 1)));
        }
    }

    double evaluate(std::span<const float> x, std::span<float> gradient) const {
        double value = 0;
        for (std::size_t i = 0; i < dimensions; ++i) {
            gradient[i] = curvature[i] * x[i];
            value += 0.5 * x[i] * gradient[i];
        }
        return value;
    }
};

void train(opt8bit::Algorithm algorithm) {
    const bool adam = algorithm == opt8bit::Algorithm::adamw;
    const opt8bit::Parameters p{.beta2 = adam ? 0.98f : 0.99f, .weight_decay = 0.01f};
    opt8bit::Reference reference(dimensions, algorithm, p);
    opt8bit::Optimizer quantized(dimensions, algorithm, p, {.threads = 4, .chunk_blocks = 1});
    const Objective problem;
    std::vector<float> a(dimensions), g(dimensions);
    test::fill(a, 417);
    auto b = a;
    const double initial = problem.evaluate(a, g);
    for (int step = 0; step < iterations; ++step) {
        const float lr = (adam ? 0.025f : 0.012f) * (iterations - step) / iterations;
        problem.evaluate(a, g);
        reference.step(a, g, lr);
        problem.evaluate(b, g);
        quantized.step(b, g, lr);
    }
    const auto fp = problem.evaluate(a, g);
    const auto low = problem.evaluate(b, g);
    std::printf("%s quadratic initial=%.9g fp32=%.9g 8bit=%.9g\n",
                adam ? "AdamW" : "Lion", initial, fp, low);
    std::fflush(stdout);
    CHECK(fp < initial * 1e-8);
    CHECK(low < initial * 1e-8);
    CHECK(std::abs(fp - low) < initial * 1e-9);
}

} // namespace test

int main() {
    for (auto algorithm : test::algorithms) {
        test::train(algorithm);
    }
}
