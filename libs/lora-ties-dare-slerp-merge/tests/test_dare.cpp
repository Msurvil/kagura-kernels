#include "support.hpp"

int main() {
    lora::Options options{lora::Method::DARE};
    options.drop_probability = 0.5;
    options.seed = 0;
    // The first eight SplitMix64 words have top bits 10010001.
    test::Vector row(8, 1), unit{1};
    const lora::Adapter<double> x{row, unit, 1, 1};
    const std::array inputs{x, x};
    constexpr std::array first{1.0, 0.0};
    lora::Workspace<double> fixed({1, 8, 1}, inputs, options);
    test::Vector out(8), again(8);
    fixed.delta(inputs, out, first);
    fixed.delta(inputs, again, first);
    CHECK(out == again);
    CHECK(out == test::Vector({2,0,0,2,0,0,0,2}));
    constexpr std::array second{0.0, 1.0};
    fixed.delta(inputs, again, second);
    CHECK(out != again);

    test::Vector values(131071, 1);
    for (double p : {0.0, 0.1, 0.5, 0.85}) {
        options.drop_probability = p;
        options.seed = 876;
        const auto delta = test::row_delta(options, {values, values, values});
        double mean = 0;
        for (double value : delta) {
            const double count = value * (3 * (1 - p));
            CHECK(std::abs(count - std::round(count)) < 1e-12);
            mean += value / double(delta.size());
        }
        const double stderr_mean = std::sqrt(p / ((1 - p) * 3 * double(delta.size())));
        CHECK(std::abs(mean - 1) < 5 * stderr_mean + 1e-10);
    }
    options.drop_probability = 0;
    CHECK(test::row_delta(options, {{-2, 3}, {4, 7}}) == test::Vector({1, 5}));
}
