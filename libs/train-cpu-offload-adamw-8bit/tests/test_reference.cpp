#include "check.hpp"

#include <array>

using namespace adamw8;

int main() {
    Options o{0.025f, 0.8f, 0.97f, 0.002f, 0.12f, 1.25f};
    AdamW32 fp(2, o);
    Config config;
    config.adam = o;
    AdamW8 q(2, config);
    std::array<float, 2> w{0.5f, -2.0f}, qw = w;
    double oracle[2]{w[0], w[1]}, m[2]{}, v[2]{};
    for (int t = 1; t <= 120; ++t) {
        std::array<float, 2> g{t % 2 ? -3.0f : 0.1f, t % 2 ? 4.0f : -0.3f};
        const auto original = g;
        const double scale = std::min(1.0, o.max_grad_norm / std::hypot(double(g[0]), double(g[1])));
        fp.step(w, g);
        check(g == original);
        if (t == 1) {
            q.step(qw, g);
            check(qw == w);
            check(q.moments().scales(0).m == std::abs(fp.first()[1]));
            check(q.moments().scales(0).v == fp.second()[1]);
        }
        for (int i = 0; i < 2; ++i) {
            const double x = g[i] * scale;
            m[i] = o.beta1 * m[i] + (1.0 - o.beta1) * x;
            v[i] = o.beta2 * v[i] + (1.0 - o.beta2) * x * x;
            const auto mh = m[i] / (1 - std::pow(double(o.beta1), t));
            const auto vh = v[i] / (1 - std::pow(double(o.beta2), t));
            oracle[i] -= o.learning_rate * (o.weight_decay * oracle[i] + mh / (std::sqrt(vh) + o.eps));
            check(std::abs(w[i] - oracle[i]) < 5e-6);
            check(std::abs(fp.first()[i] - m[i]) < 2e-7);
            check(std::abs(fp.second()[i] - v[i]) < 1e-6);
        }
        check(fp.steps() == std::uint64_t(t));
    }

    // With no gradient, only decoupled weight decay acts on the weights.
    config.adam = {0.25f, 0, 0, 0.125f, 0.5f, 0};
    AdamW8 decay(256, config);
    std::vector<float> x(256, -2), g(256);
    decay.step(x, g);
    check(std::all_of(x.begin(), x.end(), [](float w) { return w == -1.75f; }));
    check(decay.moments().scales(0).m == 0 && decay.moments().scales(0).v == 0);
    std::fill(g.begin(), g.end(), 0.125f);
    decay.step(x, g);
    check(x.front() == -1.65625f);
}
