#include "test.hpp"

#include <limits>

int main() {
    std::array<float, 64> x{}, weights{};
    constexpr float huge = std::numeric_limits<float>::max();
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    for (auto mode : test::modes) {
        for (int bits : test::bits) {
            qmse::Options options;
            options.mode = mode;
            options.bits = bits;
            options.cosine_weight = 0.45;
            options.p_min = 0.0;
            for (float constant : {0.0f, -0.0f, 3.25f, -7.125f, huge, -tiny}) {
                x.fill(constant);
                const auto result = qmse::optimize(x, options);
                CHECK(result.status == qmse::Status::ok && result.converged);
                CHECK(result.evaluations == 1 && result.iterations == 0);
                CHECK(result.best.ratio == 1.0 && result.best.mse == 0.0);
                CHECK(result.best.objective == 0.0 && result.best.cosine == 1.0);
                const auto& q = result.best.quantizer;
                CHECK(q.decode(q.encode(constant)) == constant);
            }
            x.fill(0.0f);
            x[0] = 1.0f;
            x[1] = -1.0f;
            const auto zero_clip = qmse::evaluate(x, 0.0, options);
            CHECK(zero_clip.point.cosine == 0.0);
            CHECK(zero_clip.point.mse == 2.0 / x.size());
            CHECK(zero_clip.point.quantizer.scale == 0.0);
            weights.fill(0.0f);
            const auto ignored = qmse::optimize(x, options, weights);
            CHECK(ignored.best.objective == 0.0 && ignored.best.ratio == 1.0);
            weights[3] = 1.0f;
            const auto only_zero = qmse::evaluate(x, 1.0, options, weights);
            CHECK(only_zero.point.cosine == (mode == qmse::Mode::symmetric ? 1.0 : 0.0));

            for (float magnitude : {huge, tiny}) {
                weights.fill(magnitude);
                x[0] = magnitude;
                x[1] = -magnitude;
                x[2] = magnitude / 3.0f;
                const auto extreme = qmse::optimize(x, options, weights);
                CHECK(extreme.status == qmse::Status::ok);
                CHECK(std::isfinite(extreme.baseline.objective));
                CHECK(std::isfinite(extreme.best.objective));
                CHECK(extreme.best.mse <= extreme.baseline.mse);
                CHECK(extreme.best.cosine >= -1.0 && extreme.best.cosine <= 1.0);
            }
        }
    }
}
