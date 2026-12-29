#include "test.hpp"

namespace test {

void compare_results(const qmse::Result& a, const qmse::Result& b) {
    CHECK(a.status == qmse::Status::ok && b.status == qmse::Status::ok);
    CHECK(a.evaluations == b.evaluations);
    CHECK(a.iterations == b.iterations);
    CHECK(a.converged == b.converged);
    test::compare(a.baseline, b.baseline);
    test::compare(a.best, b.best);
}

} // namespace test

int main() {
    test::Generator random;
    alignas(32) std::array<float, 257> data{}, weights{};
    const bool simd = qmse::avx2_available();
    const auto expected = simd ? qmse::Backend::avx2 : qmse::Backend::scalar;
    for (std::size_t n : test::sizes) {
        auto values = std::span(data).subspan(1, n);
        auto importance = std::span(weights).subspan(1, n);
        for (auto& v : values) v = random.laplace();
        for (auto& w : importance) w = float(random.uniform());
        importance.back() = 0.0f;
        qmse::Options options;
        options.backend = qmse::Backend::avx2;
        const auto requested = qmse::optimize(values, options);
        CHECK(requested.status == (simd ? qmse::Status::ok : qmse::Status::backend_unavailable));
        if (simd) CHECK(requested.backend == qmse::Backend::avx2);

        for (int bits : test::bits) {
            options.bits = bits;
            for (auto mode : test::modes) {
                options.mode = mode;
                for (auto method : test::methods) {
                    options.method = method;
                    for (double w_cos : {0.0, 0.62, 1.0}) {
                        options.cosine_weight = w_cos;
                        for (std::span<const float> w : {std::span<float>{}, importance}) {
                            options.backend = qmse::Backend::scalar;
                            const auto scalar = qmse::optimize(values, options, w);
                            CHECK(scalar.backend == qmse::Backend::scalar);
                            auto automatic = options;
                            automatic.backend = qmse::Backend::automatic;
                            const auto chosen = qmse::optimize(values, automatic, w);
                            CHECK(chosen.backend == expected);
                            CHECK(chosen.converged);
                            test::compare_results(scalar, chosen);
                            test::compare_results(chosen, qmse::optimize(values, automatic, w));
                            CHECK(chosen.best.mse <= chosen.baseline.mse);
                            CHECK(chosen.best.objective <= chosen.baseline.objective);
                            CHECK(chosen.best.ratio >= options.p_min && chosen.best.ratio <= 1.0);
                            for (double ratio : {0.0, 0.05, 0.5, 0.91, 1.0}) {
                                const auto ref = qmse::evaluate(values, ratio, options, w);
                                const auto fast = qmse::evaluate(values, ratio, automatic, w);
                                CHECK(ref.status == qmse::Status::ok && fast.status == ref.status);
                                test::compare(ref.point, fast.point);
                            }
                        }
                    }
                }
            }
        }
    }

    // Exact half-way cases on either side of zero.
    data.fill(0.5f);
    data[0] = 3.0f;
    data[1] = -3.0f;
    data[2] = -1.5f;
    data[3] = 2.5f;
    const auto ties = std::span(data).first(32);
    const auto ref = qmse::evaluate(ties, 1.0, {.bits = 3, .backend = qmse::Backend::scalar});
    test::compare(ref.point, qmse::evaluate(ties, 1.0, {.bits = 3}).point);
}
