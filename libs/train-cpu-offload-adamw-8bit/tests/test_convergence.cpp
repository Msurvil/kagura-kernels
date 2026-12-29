#include "check.hpp"

using namespace adamw8;
using Tensor = std::vector<float>;

template<class Objective>
void compare(const char* name, const Tensor& initial, Objective objective, Options options,
             int iterations, std::size_t width) {
    Tensor a = initial, b = initial, g(a.size());
    AdamW32 fp(a.size(), options);
    AdamW8 quant(a.size(), {.adam = options, .block_size = width});
    check(fp.state_bytes() == 4 * quant.moments().state_bytes());
    const auto start = objective(initial, g);
    for (int t = 0; t < iterations; ++t) {
        objective(a, g);
        fp.step(a, g);
        objective(b, g);
        quant.step(b, g);
    }
    const double loss32 = objective(a, g), loss8 = objective(b, g);
    const double gap = std::abs(loss8 - loss32) / loss32;
    std::printf("%s width=%zu steps=%d initial=%.9g fp32=%.9g quant=%.9g gap=%.6f%%\n",
                name, width, iterations, start, loss32, loss8, gap * 100);
    std::fflush(stdout);
    check(loss32 > 0 && loss32 < 0.3 * start && loss8 < 0.3 * start);
    check(gap < 0.01);
}

double quadratic(const Tensor& w, Tensor& g) {
    double loss = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const float curvature = 0.5f + float(i % 101) / 100;
        g[i] = curvature * w[i];
        loss += double(g[i]) * w[i];
    }
    return 0.5 * loss / w.size();
}

double rosenbrock(const Tensor& w, Tensor& g) {
    double loss = 0;
    for (std::size_t i = 0; i < w.size(); i += 2) {
        const double x = w[i], y = w[i + 1];
        const double r = y - x * x;
        loss += (1 - x) * (1 - x) + 100 * r * r;
        g[i] = float(2 * (x - 1) - 400 * x * r);
        g[i + 1] = float(200 * r);
    }
    return loss / (w.size() / 2);
}

struct Regression {
    static constexpr std::size_t cols = 272, rows = 640;
    Tensor design = Tensor(rows * cols);
    std::vector<double> target = std::vector<double>(rows);

    Regression() {
        std::uint32_t rng = 763;
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                rng = 1664525u * rng + 1013904223u;
                const float x = float(rng >> 8) / 8388608 - 1;
                design[i * cols + j] = x;
                target[i] += x * (double((j * 29) % 107) / 53 - 1);
            }
        }
    }

    double operator()(const Tensor& w, Tensor& g) const {
        double loss = 0;
        std::fill(g.begin(), g.end(), 0);
        for (std::size_t i = 0; i < rows; ++i) {
            const auto* row = design.data() + i * cols;
            double residual = -target[i];
            for (std::size_t j = 0; j < cols; ++j) residual += double(row[j]) * w[j];
            loss += residual * residual;
            for (std::size_t j = 0; j < cols; ++j) g[j] += float(residual / rows) * row[j];
        }
        return 0.5 * loss / rows;
    }
};

int main() {
    Tensor w(4099);
    for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = float(int((i * 23) % 199) - 99) / 50;
    for (const auto width : {256, 2048})
        compare("quadratic", w, quadratic, {.learning_rate = 0.01f}, 100, width);

    compare("regression", Tensor(Regression::cols), Regression{}, {.learning_rate = 0.01f}, 50, 256);
    Tensor pairs(256);
    for (std::size_t i = 0; i < pairs.size(); i += 2) {
        pairs[i] = -1.2f;
        pairs[i + 1] = 1;
    }
    compare("Rosenbrock", pairs, rosenbrock, {.learning_rate = 0.01f, .weight_decay = 0}, 2500, 256);
}
