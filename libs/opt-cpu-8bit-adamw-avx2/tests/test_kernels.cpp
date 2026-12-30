#include "support.hpp"

namespace test {

void check_moment(opt8bit::MomentView actual, opt8bit::Moment kind, std::span<const float> fp) {
    const auto& book = opt8bit::codebook(kind);
    CHECK(actual.kind == kind);
    CHECK(actual.codes.size() == fp.size());
    CHECK(actual.scales.size() == opt8bit::block_count(fp.size()));
    for (std::size_t b = 0; b < actual.scales.size(); ++b) {
        const auto start = b * opt8bit::block_size;
        const auto end = std::min(start + opt8bit::block_size, fp.size());
        float scale = 0;
        for (auto i = start; i < end; ++i) {
            scale = std::max(scale, std::abs(fp[i]));
        }
        CHECK(actual.scales[b] == scale);
        for (auto i = start; i < end; ++i) {
            const auto expected = scale ? book.encode(fp[i] / scale) : book.zero();
            CHECK(actual.codes[i] == expected);
            CHECK(actual.at(i) == book.values()[expected] * scale);
        }
    }
}

void check_steps(opt8bit::Algorithm algorithm, std::size_t n) {
    const bool adam = algorithm == opt8bit::Algorithm::adamw;
    const opt8bit::Parameters p{.beta1 = 0.875f, .beta2 = 0.96875f, .epsilon = 1e-6f,
                                .weight_decay = 0.125f, .max_grad_norm = 3.25f};
    opt8bit::Optimizer optimizer(n, algorithm, p);
    std::vector<float> w(n), g(n), m(n), v(adam ? n : 0);
    test::fill(w, 1453);
    auto expected = w;
    for (int t = 1; t <= 12; ++t) {
        test::fill(g, 527u * t);
        if (t == 3) {
            std::fill(g.begin(), g.end(), 0);
        }
        const auto lr = 0.02f / t;
        double sum = 0;
        for (double x : g) {
            sum += x * x;
        }
        const float clip = sum > 3.25 * 3.25 ? static_cast<float>(3.25 / std::sqrt(sum)) : 1;
        const float inv_m = static_cast<float>(1 / (1 - std::pow(0.875, t)));
        const float inv_v = static_cast<float>(1 / (1 - std::pow(0.96875, t)));
        for (std::size_t i = 0; i < n; ++i) {
            const auto old = optimizer.momentum().at(i);
            const auto x = g[i] * clip;
            const auto blend = std::fma(p.beta1, old, (1 - p.beta1) * x);
            float update;
            if (adam) {
                const auto prev_v = optimizer.variance().at(i);
                m[i] = blend;
                v[i] = std::fma(p.beta2, prev_v, (1 - p.beta2) * (x * x));
                update = (blend * inv_m) / (std::sqrt(v[i] * inv_v) + p.epsilon);
            } else {
                update = static_cast<float>((blend > 0) - (blend < 0));
                m[i] = std::fma(p.beta2, old, (1 - p.beta2) * x);
            }
            expected[i] = std::fma(-lr, update, expected[i] * (1 - lr * p.weight_decay));
        }
        optimizer.step(w, g, lr);
        CHECK(test::identical(w, expected));
        test::check_moment(optimizer.momentum(), opt8bit::Moment::momentum, m);
        test::check_moment(optimizer.variance(), opt8bit::Moment::variance, v);
    }
}

} // namespace test

int main() {
    for (auto algorithm : test::algorithms) {
        for (auto n : {1, 7, 8, 9, 255, 256, 257, 511, 1024, 1781}) {
            test::check_steps(algorithm, n);
        }
    }
}
