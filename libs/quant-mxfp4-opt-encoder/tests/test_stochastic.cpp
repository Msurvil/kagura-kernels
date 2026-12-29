#include "check.hpp"

#include <algorithm>

namespace {

constexpr auto stochastic = mxfp4::Mode::StochasticRounding;

template<class T>
void check_means() {
    constexpr std::uint64_t trials = 100000;
    test::Values<T> input{};
    test::Values<double> sum{}, variance{};
    for (std::size_t i = 0; i < 28; ++i) {
        const std::size_t k = i % 7;
        const double lo = mxfp4::magnitudes[k];
        const double hi = mxfp4::magnitudes[k + 1];
        const double p = (i / 7 < 2) ? 0.25 : 0.625;
        const double a = lo + p * (hi - lo);
        input[i] = static_cast<T>((i / 7 % 2) ? -a : a);
        variance[i] = p * (1 - p) * (hi - lo) * (hi - lo);
    }
    input[28] = -T{0};
    input[29] = -T{6};
    input[30] = T{1.5};
    input[31] = T{6};

    for (std::uint64_t j = 0; j < trials; ++j) {
        const auto block = test::encode_one(input, {stochastic, mxfp4::Backend::Auto, 7331, j});
        CHECK(block.scale == 127);
        const auto decoded = test::decode_one<double>(block);
        for (std::size_t i = 0; i < input.size(); ++i) {
            if (i < 28) {
                const auto k = i % 7;
                CHECK((block.code(i) & 7u) == k || (block.code(i) & 7u) == k + 1);
                CHECK(std::signbit(decoded[i]) == std::signbit(input[i]));
            } else {
                CHECK(test::identical(decoded[i], static_cast<double>(input[i])));
            }
            sum[i] += decoded[i];
        }
    }
    double worst = 0;
    for (std::size_t i = 0; i < 28; ++i) {
        const double error = std::abs(sum[i] / trials - input[i]);
        const double standard_error = std::sqrt(variance[i] / trials);
        worst = std::max(worst, error / standard_error);
        CHECK(error < 5 * standard_error);
    }
    std::printf("FP%zu, 100000 trials: max mean error %.3f standard errors\n",
                8 * sizeof(T), worst);
}

} // namespace

int main() {
    ::check_means<float>();
    ::check_means<double>();

    test::Values<double> x;
    x.fill(0.25);
    x.back() = 6;
    const auto first = test::encode_one(x, {stochastic});
    CHECK(first.code(0) == 0 && first.code(1) == 1);
    CHECK(first == test::encode_one(x, {stochastic}));
    CHECK(first != test::encode_one(x, {stochastic, mxfp4::Backend::Auto, 1}));

    // Force the first SplitMix word to zero. A probability of exactly 2^-64
    // should still have a nonempty interval of upward outcomes.
    constexpr std::uint64_t seed = 0 - 0x9e3779b97f4a7c15ULL;
    x[0] = 0x1p-65;
    CHECK(test::encode_one(x, {stochastic, mxfp4::Backend::Auto, seed}).code(0) == 1);
    x[0] = std::numeric_limits<double>::denorm_min();
    x.back() = 0x1p129;
    CHECK(test::encode_one(x, {stochastic, mxfp4::Backend::Auto, seed}).code(0) == 0);
}
