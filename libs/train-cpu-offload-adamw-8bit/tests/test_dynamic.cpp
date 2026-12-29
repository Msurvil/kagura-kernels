#include "check.hpp"

using namespace adamw8;

int main() {
    constexpr std::size_t n = 257;
    Moments dynamic(n, 256, Mapping::dynamic);
    Moments linear(n, 256, Mapping::linear);
    Moments power(n, 256, Mapping::power);
    std::vector<float> m(n), v(n), dm(n), dv(n), lm(n), lv(n), pm(n), pv(n);
    for (int mode : {0, 1, 2, 3, 0}) {
        for (std::size_t i = 0; i < n; ++i) {
            m[i] = (i % 2 ? 1 : -1) * (1.0f - float(i % 101) / 150);
            v[i] = 2.0f - float(i % 77) / 50;
        }
        if (mode & 1) m[31] = 0.001f;
        if (mode & 2) v[64] = 0.0001f;
        dynamic.store(m, v);
        linear.store(m, v);
        power.store(m, v);
        dynamic.load(dm, dv);
        linear.load(lm, lv);
        power.load(pm, pv);
        check(dynamic.state_bytes() == 2 * n);
        check(dynamic.scales(0).m == 1 && dynamic.scales(0).v == 2);
        check(pm != lm && pv != lv);
        check(dm == ((mode & 1) ? pm : lm));
        check(dv == ((mode & 2) ? pv : lv));
    }

    // Verify that the next step consumes the previous map when ranges change.
    Config config{.adam = {.beta1 = 0.5f, .beta2 = 0.5f}, .mapping = Mapping::dynamic};
    AdamW8 optimizer(n, config);
    std::vector<float> w(n), g(n, 1);
    for (int t = 0; t < 12; ++t) {
        g[33] = t < 6 ? 1e-6f : 1.0f;
        g[254] = t < 6 ? 1.0f : -0.5f;
        optimizer.moments().load(dm, dv);
        float peak_m = 0, peak_v = 0;
        for (std::size_t i = 0; i < 256; ++i) {
            peak_m = std::max(peak_m, std::abs(std::fma(0.5f, g[i], dm[i] * 0.5f)));
            peak_v = std::max(peak_v, std::fma(0.5f * g[i], g[i], dv[i] * 0.5f));
        }
        const float inv_bias = static_cast<float>(1.0 / (1.0 - std::ldexp(1.0, -t - 1)));
        auto expected = w;
        const auto& o = config.adam;
        for (std::size_t i = 0; i < n; ++i) {
            const float first = std::fma(0.5f, g[i], dm[i] * 0.5f);
            const float second = std::fma(0.5f * g[i], g[i], dv[i] * 0.5f);
            const float direction = first * inv_bias / (std::sqrt(second * inv_bias) + o.eps);
            const float decayed = std::fma(-o.learning_rate * o.weight_decay, w[i], w[i]);
            expected[i] = std::fma(-o.learning_rate, direction, decayed);
        }
        optimizer.step(w, g);
        check(expected == w);
        const auto s = optimizer.moments().scales(0);
        check(s.m == peak_m && s.v == peak_v);
        optimizer.moments().load(dm, dv);
        check(dv[33] > 0 && std::isfinite(w[33]));
    }
}
