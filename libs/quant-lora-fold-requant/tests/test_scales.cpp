#include "support.hpp"

namespace {
// Independent exhaustive error oracle. Enumerate every finite multiplier,
// using arithmetic definitions of the grids and no library scale selection.
double exhaustive(qlfr::Format f, const test::Floats& x) {
    double best = std::numeric_limits<double>::infinity();
    if (f == qlfr::Format::q8_0) {
        for (int bits = 1; bits < 0x7c00; ++bits) {
            const int exp = bits / 1024;
            const double magnitude = std::ldexp((exp ? 1024 : 0) + bits % 1024,
                                                std::max(exp, 1) - 25);
            for (const double scale : {magnitude, -magnitude}) {
                double error = 0;
                for (float v : x) {
                    const double q = std::clamp(std::round(v / scale), -128.0, 127.0);
                    const double diff = v - scale * q;
                    error += diff * diff;
                }
                best = std::min(best, error);
            }
        }
    } else {
        const bool four = f == qlfr::Format::mxfp4;
        for (int exponent = -127; exponent <= 127; ++exponent) {
            double error = 0;
            for (float v : x) {
                double distance = std::abs(v);
                for (int code = 1; code <= (four ? 7 : 126); ++code) {
                    const int unit = four ? 2 : 8;
                    const int e = code / unit;
                    const double significand = (e ? 1 : 0) + static_cast<double>(code % unit) / unit;
                    const double level = std::ldexp(significand,
                        exponent + std::max(1, e) - (four ? 1 : 7));
                    if (level <= std::numeric_limits<float>::max()) {
                        distance = std::min(distance, std::abs(std::abs(v) - level));
                    }
                }
                error += distance * distance;
            }
            best = std::min(best, error);
        }
    }
    return best;
}

void check_scale(qlfr::Format f, const test::Floats& x) {
    const auto bytes = test::encode(1, x.size(), f, x);
    const auto y = test::decode({1, x.size(), f, bytes});
    double cost = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double diff = static_cast<double>(x[i]) - y[i];
        cost += diff * diff;
    }
    const auto optimal = ::exhaustive(f, x);
    CHECK(cost <= optimal * (1 + 1e-13));
}
} // namespace

int main() {
    for (auto f : test::formats) {
        for (const auto amp : {0x1p-130f, 0x1p-22f, 0x1p-14f, 0.04f, 1.0f, 67000.0f, 0x1p+24f}) {
            ::check_scale(f, test::random_values(32, 763, amp));
            ::check_scale(f, test::random_values(7, 985, amp));
        }
        ::check_scale(f, {6.25f, -6.5f, 1.25f, -0.75f, 1.75f, 2.5f});
        ::check_scale(f, {128, -127, -127.5f, 127.75f});
        ::check_scale(f, {0.0f, 1.0f, 2.0f, 1.5f, -1.0f});
        ::check_scale(f, {0x1p+127f, std::numeric_limits<float>::max()});
        ::check_scale(f, {0.013071f});
        for (unsigned n = 1; n <= 32; ++n) {
            const float amp = std::ldexp(1.0f, static_cast<int>(n) - 18);
            ::check_scale(f, test::random_values(n, 1234567 * n, amp));
        }
    }
}
