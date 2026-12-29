#include "check.hpp"
#include "kvcal/calibration.hpp"
#include <algorithm>
#include <array>
#include <limits>

int main() {
    using kvcal::Method;
    const kvcal::Spec spec{7, 2, 2, 1, kvcal::Format::i8_symmetric};
    std::vector<float> x;
    for (int t = 1; t <= 10000; ++t)
        x.insert(x.end(), {-static_cast<float>(t), 0, 3, static_cast<float>(t % 13)});
    std::array<kvcal::Statistics, 4> stats{};
    const auto p = kvcal::calibrate(spec, x, Method::p999, {}, stats);
    CHECK(p.spec == spec);
    CHECK(stats[0].count == 10000 && stats[0].minimum == -10000 && stats[0].maximum == -1);
    CHECK(stats[0].absmax == 10000 && stats[0].p999 == 9990 && stats[0].p9999 == 9999);
    CHECK(p.scales[0].step == 9990.0f / 127);
    CHECK(p.scales[1].step == 1 && p.scales[2].step == 3.0f / 127);
    CHECK(stats[3].absmax == 12);
    CHECK(kvcal::calibrate(spec, x, Method::p9999).scales[0].step == 9999.0f / 127);

    const kvcal::Spec grouped{1, 1, 5, 3, kvcal::Format::u4_asymmetric};
    const std::array<float, 10> rows{-2, 1, 13, 1, 2, 0, -1, 1, -3, 0};
    std::array<kvcal::Scale, 4> scales{};
    std::array<float, 3> scratch{};
    kvcal::calibrate_tokens(grouped, rows, scales, Method::p999, {}, stats, scratch);
    CHECK(stats[0].minimum == -2 && stats[0].count == 3 && stats[0].p9999 == 13);
    CHECK(stats[1].count == 2 && stats[1].absmax == 2);
    CHECK(stats[2].absmax == 1 && stats[3].minimum == -3);
    CHECK(scales[0].zero_point == 2 && scales[3].zero_point == 15);

    // Independent reference sweep over a known interior optimum.
    const kvcal::Spec one{0, 1, 1, 1, kvcal::Format::i8_symmetric};
    const std::array<float, 5> values{127, 0.83f, -1.66f, 8.3f, -83};
    const std::array<double, 5> weights{0, 1, 2, 3, 4};
    std::array<kvcal::Statistics, 1> report{};
    const auto mse = kvcal::calibrate(one, values, Method::mse, weights, report);
    double best = std::numeric_limits<double>::infinity();
    int winner = 0;
    for (int percent = 100; percent >= 70; --percent) {
        const double step = percent / 100.0;
        double loss = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double code = std::clamp(std::round(values[i] / step), -127.0, 127.0);
            loss += weights[i] * std::pow(code * step - values[i], 2);
        }
        if (loss < best) {
            best = loss;
            winner = percent;
        }
    }
    CHECK(winner == 83);
    CHECK(report[0].alpha == winner / 100.0f);
    CHECK(mse.scales[0].step == report[0].alpha);
    CHECK(kvcal::calibrate(one, values, Method::mse).scales[0].step == 1);

    const kvcal::Spec token{0, 1, 5, 5, one.format};
    std::array<kvcal::Scale, 1> per_token{};
    kvcal::calibrate_tokens(token, values, per_token, Method::mse, weights);
    CHECK(per_token[0] == mse.scales[0]);
    std::vector<float> sparse(1000);
    sparse[7] = 127;
    CHECK(kvcal::calibrate(one, sparse, Method::p999).scales[0].step == 1);
}
