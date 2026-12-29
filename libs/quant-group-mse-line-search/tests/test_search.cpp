#include "test.hpp"

int main() {
    std::array<float, 32> x{}, importance{};
    x.fill(2.0f);
    x[0] = 4.0f;
    importance.fill(1.0f);
    importance[0] = 5.0f;
    for (auto method : test::methods) {
        qmse::Options options;
        options.method = method;
        options.bits = 2;
        options.p_min = 0.5;
        options.tolerance = 1e-8;
        // Throughout [0.5, 1) all codes are +1. The optimum clip is the mean.
        const auto plain = qmse::optimize(x, options);
        CHECK(plain.status == qmse::Status::ok && plain.converged);
        CHECK(std::abs(plain.best.ratio - 66.0 / 128) < options.tolerance);
        CHECK(plain.best.mse < plain.baseline.mse);
        const auto weighted = qmse::optimize(x, options, importance);
        CHECK(weighted.status == qmse::Status::ok && weighted.converged);
        CHECK(std::abs(weighted.best.ratio - 82.0 / 144) < options.tolerance);
        CHECK(weighted.evaluations <= options.grid_intervals + options.max_iterations + 2);
        if (method == qmse::Method::brent) CHECK(weighted.iterations < 12);
        test::compare(weighted.best, qmse::evaluate(x, weighted.best.ratio, options, importance).point);

        options.p_min = 0.75;
        const auto left = qmse::optimize(x, options);
        CHECK(left.converged && left.best.ratio == options.p_min);
        options.p_min = 1.0;
        const auto right = qmse::optimize(x, options);
        CHECK(right.converged && right.best.ratio == 1.0 && right.evaluations == 1);
        options.p_min = std::nextafter(1.0, 0.0);
        CHECK(qmse::optimize(x, options).best.ratio >= options.p_min);
        options.p_min = 0.0;
        options.max_iterations = 1;
        const auto capped = qmse::optimize(x, options);
        CHECK(!capped.converged && capped.iterations == 1);
        CHECK(capped.best.mse <= capped.baseline.mse);

        // One-sided affine group. All but the minimum share the top code
        // around the MSE optimum, so the upper endpoint is their weighted mean.
        std::array<float, 32> positive{};
        positive.fill(6.75f);
        positive[0] = 8.0f;
        positive[1] = 2.0f;
        options = {};
        options.method = method;
        options.mode = qmse::Mode::asymmetric;
        options.bits = 2;
        const auto affine = qmse::optimize(positive, options, importance);
        CHECK(affine.converged && affine.best.quantizer.clip_lo == 2.0);
        const double expected_hi = (5 * 8.0 + 30 * 6.75) / 35;
        CHECK(std::abs(affine.best.quantizer.clip_hi - expected_hi) < 6 * options.tolerance);

        positive[2] = 3.8f;
        const auto mse_only = qmse::optimize(positive, options, importance);
        // The unclipped endpoint has a better angle than the lower-MSE basin.
        options.cosine_weight = 0.999;
        const auto endpoint = qmse::optimize(positive, options, importance);
        CHECK(endpoint.converged && endpoint.best.ratio == 1.0);
        CHECK(endpoint.best.cosine > mse_only.best.cosine);
        options.cosine_weight = 0.995;
        const auto joint = qmse::optimize(positive, options, importance);
        CHECK(joint.converged && joint.best.objective < joint.baseline.objective);
        CHECK(joint.best.cosine > mse_only.best.cosine);
        for (int i = 0; i <= 4096; ++i) {
            const double p = 0.25 + 0.75 * i / 4096;
            const auto point = qmse::evaluate(positive, p, options, importance).point;
            if (point.mse <= joint.baseline.mse) {
                CHECK(joint.best.objective <= point.objective + 1e-12);
            }
        }
    }

    // With only two candidates the angle favors the more distorted reconstruction.
    x.fill(0.16f);
    x[0] = 1.0f;
    qmse::Options options;
    options.bits = 2;
    options.cosine_weight = 0.8;
    options.grid_intervals = 1;
    options.tolerance = 1.0;
    const auto guarded = qmse::optimize(x, options);
    CHECK(guarded.best.ratio == 1.0);
    options.protect_mse = false;
    const auto free = qmse::optimize(x, options);
    CHECK(free.best.ratio == options.p_min);
    CHECK(free.best.objective < guarded.best.objective);
    CHECK(free.best.mse > guarded.best.mse);
}
