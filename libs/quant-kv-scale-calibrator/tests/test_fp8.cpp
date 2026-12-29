#include "check.hpp"
#include "kvcal/calibration.hpp"
#include <array>
#include <limits>

int main() {
    for (int i = 0; i < 256; ++i) {
        const auto code = static_cast<std::uint8_t>(i);
        const auto x = kvcal::decode_e4m3(code);
        if ((i & 127) == 127) {
            CHECK(std::isnan(x));
            continue;
        }
        const int exponent = (i >> 3) & 15;
        const int fraction = i & 7;
        const double ref = exponent ? std::ldexp(1.0 + fraction / 8.0, exponent - 7) : fraction / 512.0;
        CHECK(std::abs(x) == ref);
        CHECK(std::signbit(x) == (i >= 128));
        CHECK(kvcal::encode_e4m3(x) == code);
    }
    for (int i = 0; i < 126; ++i) {
        const auto lo = kvcal::decode_e4m3(static_cast<std::uint8_t>(i));
        const auto hi = kvcal::decode_e4m3(static_cast<std::uint8_t>(i + 1));
        const auto mid = (lo + hi) / 2;
        CHECK(kvcal::encode_e4m3(mid) == i + (i & 1));
        CHECK(kvcal::encode_e4m3(-mid) == 128 + i + (i & 1));
        CHECK(kvcal::encode_e4m3(std::nextafter(mid, lo)) == i);
        CHECK(kvcal::encode_e4m3(std::nextafter(mid, hi)) == i + 1);
    }
    CHECK(kvcal::encode_e4m3(std::numeric_limits<float>::infinity()) == 126);
    CHECK(kvcal::encode_e4m3(-1e30f) == 254);
    CHECK(kvcal::encode_e4m3(std::numeric_limits<float>::quiet_NaN()) == 127);

    const kvcal::Spec spec{0, 1, 2, 1, kvcal::Format::e4m3};
    const std::array<float, 4> x{896, -224, 3, 0.5f};
    const auto t = kvcal::calibrate(spec, x);
    CHECK(t.scales[0].step == 2 && t.scales[1].step == 0.5f);
    std::array<std::uint8_t, 4> codes{};
    std::array<float, 4> result{};
    kvcal::quantize(spec, x, t.scales, codes);
    CHECK((codes == std::array<std::uint8_t, 4>{126, 254, 60, 56}));
    kvcal::dequantize(spec, codes, t.scales, result);
    CHECK(result == x);
}
