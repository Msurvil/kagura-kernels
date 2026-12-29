#include "test_support.hpp"

static_assert(dm::BFloat16::from_float(1.0f).bits == 0x3f80);
static_assert(dm::Float16::from_float(-2.5f).bits == 0xc100);
static_assert(static_cast<float>(dm::Float16{1}) == 0x1p-24f);
static_assert(dm::Float16::from_float(0x1p-25f).bits == 0);
static_assert(dm::Float16::from_float(0x1.8p-24f).bits == 2);
static_assert(dm::Float16::from_float(1.0f + 0x1p-11f).bits == 0x3c00);
static_assert(dm::Float16::from_float(1.0f + 0x1.8p-10f).bits == 0x3c02);
static_assert(dm::Float16::from_float(65520.0f).bits == 0x7c00);
static_assert(dm::BFloat16::from_float(1.0f + 0x1p-8f).bits == 0x3f80);
static_assert(dm::BFloat16::from_float(1.0f + 0x1.8p-7f).bits == 0x3f82);

namespace tests {

template<class T>
void formats() {
    constexpr bool half = std::same_as<T, dm::Float16>;
    constexpr int width = half ? 10 : 7;
    constexpr int bias = half ? 15 : 127;
    int count = 0;
    Example<T> example({1, 1, 0, 1, 1, 1, 65536});
    std::fill(example.q.begin(), example.q.end(), 0.0f);
    for (unsigned raw = 0; raw < 65536; ++raw) {
        const T encoded{static_cast<std::uint16_t>(raw)};
        const auto value = static_cast<float>(encoded);
        const int exponent = (raw & 0x7fff) >> width;
        const int fraction = raw & ((1 << width) - 1);
        if (exponent == 2 * bias + 1) {
            tests::check(fraction ? std::isnan(value) : std::isinf(value), "special value");
            tests::check(fraction == 0 || std::isnan(static_cast<float>(T::from_float(value))),
                         "NaN encoding");
            continue;
        }
        const int mantissa = exponent == 0 ? fraction : (1 << width) + fraction;
        const auto magnitude = std::ldexp(static_cast<float>(mantissa),
                                          std::max(1, exponent) - bias - width);
        tests::check(value == ((raw & 0x8000) ? -magnitude : magnitude), "scalar decode");
        tests::check(T::from_float(value).bits == raw, "round trip including signed zero");
        example.v[count++] = encoded;
    }
    example.run();
    for (int i = 0; i < count; ++i) {
        tests::check(example.out[i] == static_cast<float>(example.v[i]), "SIMD decode");
    }
}

} // namespace tests

int main() {
    tests::formats<dm::Float16>();
    tests::formats<dm::BFloat16>();
}
