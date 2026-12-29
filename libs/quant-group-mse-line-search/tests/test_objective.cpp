#include "test.hpp"

int main() {
    std::array<float, 32> x{4.0f, -2.0f, 1.5f, 0.25f};
    std::array<float, 32> weights{1.0f, 2.0f, 4.0f};
    qmse::Options options;
    options.backend = qmse::Backend::scalar;
    options.bits = 2;
    options.cosine_weight = 0.7;
    const auto s = qmse::evaluate(x, 0.75, options, weights);
    CHECK(s.status == qmse::Status::ok);
    // Reconstruction is [3, -3, 0, 0, ...]. The last 29 entries have no weight.
    const double mse = 12.0 / 7;
    const double cosine = 24.0 / std::sqrt(33.0 * 27);
    CHECK(s.point.mse == mse);
    CHECK(std::abs(s.point.cosine - cosine) < 1e-15);
    CHECK(std::abs(s.point.objective - (0.3 * mse + 0.7 * (1.0 - cosine))) < 1e-15);
    const auto plain = qmse::evaluate(x, 0.75, options);
    CHECK(plain.point.mse == 4.3125 / x.size());
    CHECK(std::abs(plain.point.cosine - 18.0 / std::sqrt(22.3125 * 18)) < 1e-15);
    weights.fill(1.0f);
    test::compare(plain.point, qmse::evaluate(x, 0.75, options, weights).point);

    test::Generator random;
    for (auto& value : x) value = random.laplace();
    for (auto& w : weights) w = static_cast<float>(random.uniform());
    for (const auto mode : test::modes) {
        options.mode = mode;
        for (int bits : test::bits) {
            options.bits = bits;
            for (double w_cos : {0.0, 0.375, 1.0}) {
                options.cosine_weight = w_cos;
                const auto trial = qmse::evaluate(x, 0.81, options, weights).point;
                const auto& quantizer = trial.quantizer;
                long double err = 0, nx = 0, nq = 0, dot = 0, total = 0;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    const long double original = x[i], w = weights[i];
                    const long double q = quantizer.decode(quantizer.encode(x[i]));
                    err += w * (original - q) * (original - q);
                    dot += w * original * q;
                    nx += w * original * original;
                    nq += w * q * q;
                    total += w;
                }
                const long double similarity = dot / std::sqrt(nx * nq);
                CHECK(std::abs(trial.mse - err / total) < 2e-15L);
                CHECK(std::abs(trial.cosine - similarity) < 2e-15L);
                const auto j = (1 - w_cos) * err / total + w_cos * (1 - similarity);
                CHECK(std::abs(trial.objective - j) < 2e-15L);
            }
        }
    }
}
