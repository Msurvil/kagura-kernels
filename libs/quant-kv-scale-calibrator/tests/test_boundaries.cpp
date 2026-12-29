#include "check.hpp"
#include "kvcal/attention.hpp"
#include "kvcal/calibration.hpp"
#include <array>
#include <limits>

int main() {
    using kvcal::Format;
    using kvcal::Method;
    using kvcal::Spec;
    using F = std::numeric_limits<float>;
    const Spec s{0, 1, 2, 2, Format::i8_symmetric};
    const std::array<float, 4> x{1, 2, 3, 4};
    std::array<kvcal::Scale, 2> scales{};
    std::array<std::uint8_t, 4> bytes{42, 42, 42, 42};
    std::array<float, 4> result{};
    const auto partial = std::span(x).first(3);
    REJECT(kvcal::calibrate(s, {}));
    REJECT(kvcal::calibrate(s, partial));
    REJECT(kvcal::calibrate(s, x, static_cast<Method>(99)));
    for (auto invalid : {Spec{0, 0, 1, 1, s.format}, Spec{0, 1, 0, 1, s.format},
                         Spec{0, 1, 2, 3, s.format}, Spec{0, 1, 2, 0, s.format},
                         Spec{0, 1, 1, 1, static_cast<Format>(255)}})
        REJECT(kvcal::calibrate(invalid, x));

    REJECT(kvcal::quantize(s, x, {}, bytes));
    REJECT(kvcal::quantize(s, x, scales, std::span(bytes).first(3)));
    REJECT(kvcal::dequantize(s, bytes, scales, std::span(result).first(3)));
    REJECT(kvcal::calibrate_tokens(s, x, scales, Method::p999));
    REJECT(kvcal::calibrate_tokens(s, x, std::span(scales).first(1)));
    const std::array<double, 2> weights{-1, 1};
    REJECT(kvcal::calibrate(s, x, Method::mse, weights));
    REJECT(kvcal::calibrate(s, x, Method::mse, std::span(weights).first(1)));
    for (float bad : {F::quiet_NaN(), F::infinity(), -F::infinity()}) {
        auto poisoned = x;
        poisoned.back() = bad;
        REJECT(kvcal::calibrate(s, poisoned));
        REJECT(kvcal::quantize(s, poisoned, scales, bytes));
        kvcal::OnlineCalibrator online(s);
        REJECT(online.update(poisoned));
        CHECK(online.tokens() == 0);
    }
    for (auto invalid : {kvcal::Scale{0, 0}, kvcal::Scale{-1, 0}, kvcal::Scale{F::infinity(), 0},
                         kvcal::Scale{F::quiet_NaN(), 0}, kvcal::Scale{1, -1}}) {
        scales[1] = invalid;
        REJECT(kvcal::quantize(s, x, scales, bytes));
        REJECT(kvcal::dequantize(s, bytes, scales, result));
    }
    CHECK(bytes[0] == 42 && bytes[3] == 42);

    const std::array<float, 4> extremes{-F::max(), F::max(), F::denorm_min(), 0};
    for (auto format : {Format::u4_symmetric, Format::u4_asymmetric, Format::i8_asymmetric,
                        Format::i8_symmetric, Format::e4m3}) {
        const Spec spec{0, 1, 2, 2, format};
        const auto buffer = std::span(bytes).first(2 * spec.bytes_per_token());
        kvcal::calibrate_tokens(spec, extremes, scales);
        CHECK(scales[1].step > 0);
        kvcal::quantize(spec, extremes, scales, buffer);
        kvcal::dequantize(spec, buffer, scales, result);
        for (auto v : result) CHECK(std::isfinite(v));
        CHECK(result[0] < 0 && result[1] > 0 && result[2] == F::denorm_min() && result[3] == 0);
    }

    REJECT(kvcal::attention({2, 3, 1}, x, x, x));
    REJECT(kvcal::attention({0, 1, 1}, x, x, x));
    REJECT(kvcal::attention({1, 1, 1}, {}, x, x));
    REJECT(kvcal::attention({1, 1, 1}, x, x, partial));
    REJECT(kvcal::attention({1, 1, 2}, x, partial, x));
    REJECT(kvcal::attention({1, 1, 2}, partial, x, x));
    REJECT(kvcal::verify_attention({1, 1, 2}, x, x, x, x, partial));
    REJECT(kvcal::attention({1, std::numeric_limits<std::size_t>::max(), 2}, x, x, x));
}
