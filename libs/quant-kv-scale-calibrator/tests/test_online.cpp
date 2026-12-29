#include "check.hpp"
#include "kvcal/calibration.hpp"
#include <array>

int main() {
    using kvcal::Method;
    const kvcal::Spec s{2, 2, 3, 2, kvcal::Format::i8_symmetric};
    std::vector<float> input;
    std::vector<double> weights;
    for (int t = 0; t < 257; ++t) {
        const auto x = static_cast<float>(t % 47);
        input.insert(input.end(), {x, -2 * x, 0, 12, x + 1, -x});
        weights.insert(weights.end(), {t / 300.0, 1 - t / 300.0});
    }
    input[0] = 1500;
    kvcal::OnlineCalibrator online(s);
    REJECT(online.snapshot());
    REJECT(online.score(input));
    online.update(std::span(input).first(6));
    CHECK(online.tokens() == 1);
    CHECK(online.snapshot(Method::p999) == online.snapshot());
    online.update(std::span(input).subspan(6));
    CHECK(online.tokens() == 257);
    CHECK(online.snapshot() == kvcal::calibrate(s, input));
    online.begin_mse();
    REJECT(online.begin_mse());
    REJECT(online.update(input));
    online.score(std::span(input).first(42), std::span(weights).first(14));
    REJECT(online.snapshot(Method::mse));
    REJECT(online.score(input));
    online.score(std::span(input).subspan(42), std::span(weights).subspan(14));
    CHECK(online.snapshot(Method::mse) == kvcal::calibrate(s, input, Method::mse, weights));
    online.reset();
    CHECK(online.tokens() == 0);
    online.update(input);
    CHECK(online.snapshot() == kvcal::calibrate(s, input));

    const kvcal::Spec stream{0, 1, 3, 1, kvcal::Format::e4m3};
    kvcal::OnlineCalibrator whole(stream), split(stream);
    input.clear();
    for (int i = 0; i < 100000; ++i)
        input.insert(input.end(), {static_cast<float>(i), static_cast<float>((i * 7919) % 100000), -5});
    whole.update(input);
    for (std::size_t i = 0; i < input.size(); i += 300)
        split.update(std::span(input).subspan(i, 300));
    std::array<kvcal::Statistics, 3> stats{};
    CHECK(whole.snapshot(Method::p999, stats) == split.snapshot(Method::p999));
    CHECK(whole.snapshot(Method::p9999) == split.snapshot(Method::p9999));
    for (int i = 0; i < 2; ++i) {
        CHECK(test::near(stats[i].p999, 99899, 35));
        CHECK(test::near(stats[i].p9999, 99989, 8));
        CHECK(stats[i].p999 <= stats[i].p9999 && stats[i].p9999 <= stats[i].absmax);
    }
    CHECK(stats[2].p999 == 5 && stats[2].p9999 == 5);
}
