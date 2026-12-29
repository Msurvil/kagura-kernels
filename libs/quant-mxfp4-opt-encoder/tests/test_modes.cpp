#include "check.hpp"

#include <algorithm>
#include <random>

namespace {

using mxfp4::Mode;
using Vector = test::Values<double>;

// Independent oracle for dyadic test inputs. Search all eight magnitudes
// and accumulate the squared residuals directly.
mxfp4::Block reference(const Vector& x, const Vector& w) {
    double peak = 0;
    for (double v : x) peak = std::max(peak, std::abs(v));
    int base = -127;
    while (base < 127 && std::ldexp(6., base) < peak) ++base;
    if (peak == 0) base = 0;
    double best_loss = std::numeric_limits<double>::infinity();
    mxfp4::Block best;
    for (int e : {base, base - 1, base + 1}) {
        if (e < -127 || e > 127) continue;
        mxfp4::Block block{static_cast<std::uint8_t>(e + 127), {}};
        double loss = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            unsigned code = 0;
            double error = std::abs(x[i]);
            for (unsigned k = 1; k < 8; ++k) {
                const double q = std::ldexp(static_cast<double>(mxfp4::magnitudes[k]), e);
                const double residual = std::abs(std::abs(x[i]) - q);
                if (residual < error || (residual == error && k % 2 == 0)) {
                    code = k;
                    error = residual;
                }
            }
            if (std::signbit(x[i])) code |= 8;
            block.data[i/2] |= static_cast<std::uint8_t>(code << (4 * (i % 2)));
            loss += w[i] * error * error;
        }
        if (loss < best_loss) {
            best_loss = loss;
            best = block;
        }
    }
    return best;
}

void compare_search() {
    std::mt19937 rng(80231);
    Vector x, w, unit;
    unit.fill(1);
    for (int j = 0; j < 2048; ++j) {
        const int e = static_cast<int>(rng() % 255) - 127;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = std::ldexp(static_cast<double>(static_cast<int>(rng() % 257) - 128), e - 7);
            w[i] = rng() % 32;
        }
        x[0] = std::ldexp(static_cast<double>(385 + rng() % 384), e - 7);
        const auto mse = ::reference(x, unit);
        const auto weighted = ::reference(x, w);
        for (auto backend : {mxfp4::Backend::Scalar, mxfp4::Backend::Auto}) {
            CHECK(test::encode_one(x, {Mode::MseOptimal, backend}) == mse);
            CHECK(test::encode_one<double>(x, {Mode::ImportanceWeighted, backend}, w) == weighted);
        }
    }
}

} // namespace

int main() {
    Vector x, w;
    x.fill(0.25);
    x[0] = -4;
    w.fill(1);
    constexpr mxfp4::Options weighted{Mode::ImportanceWeighted};
    const auto absmax = test::encode_one(x);
    const auto mse = test::encode_one(x, {Mode::MseOptimal});
    CHECK(absmax.scale == 127 && absmax.code(0) == 14 && absmax.code(1) == 0);
    CHECK(mse.scale == 126 && mse.code(0) == 15 && mse.code(1) == 1);
    CHECK(test::encode_one<double>(x, weighted, w) == mse);
    for (double weight : {std::numeric_limits<double>::denorm_min(),
                          std::numeric_limits<double>::max()}) {
        Vector scaled = x;
        for (double& v : scaled) v *= 4;
        w.fill(weight);
        CHECK(test::encode_one<double>(scaled, weighted, w) ==
              test::encode_one(scaled, {Mode::MseOptimal}));
    }
    w.fill(1);
    w[0] = 4;
    CHECK(test::encode_one<double>(x, weighted, w) == absmax);
    w.fill(0);
    CHECK(test::encode_one<double>(x, weighted, w) == absmax);
    w[1] = 1;
    CHECK(test::encode_one<double>(x, weighted, w) == mse);

    // Sixteen improvements of 1/16 exactly offset one error of 1.
    std::fill(x.begin() + 17, x.end(), 0.);
    CHECK(test::encode_one(x, {Mode::MseOptimal}) == test::encode_one(x));
    ::compare_search();
}
