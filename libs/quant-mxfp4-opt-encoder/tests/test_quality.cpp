#include "check.hpp"

#include <random>

namespace {

template<class T>
void heavy_tails(double degrees) {
    std::mt19937 rng(573452);
    std::student_t_distribution<double> distribution(degrees);
    double signal = 0;
    double absmax_loss = 0;
    double mse_loss = 0;
    unsigned improved = 0;
    for (int j = 0; j < 16384; ++j) {
        test::Values<T> x;
        for (T& v : x) v = static_cast<T>(distribution(rng));
        const auto baseline = test::decode_one<double>(test::encode_one(x));
        const auto optimized = test::decode_one<double>(
            test::encode_one(x, {mxfp4::Mode::MseOptimal}));
        double a = 0;
        double b = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double value = x[i];
            signal += value * value;
            a += (value - baseline[i]) * (value - baseline[i]);
            b += (value - optimized[i]) * (value - optimized[i]);
        }
        CHECK(b <= a);
        improved += b < a;
        absmax_loss += a;
        mse_loss += b;
    }
    const double initial = 10 * std::log10(signal / absmax_loss);
    const double optimal = 10 * std::log10(signal / mse_loss);
    std::printf("Student t(%.0f), FP%zu: %.4f -> %.4f dB, %u improved blocks\n",
                degrees, sizeof(T) * 8, initial, optimal, improved);
    CHECK(improved > 0);
    CHECK(optimal > initial);
}

} // namespace

int main() {
    for (double degrees : {3., 5.}) {
        ::heavy_tails<float>(degrees);
        ::heavy_tails<double>(degrees);
    }
}
