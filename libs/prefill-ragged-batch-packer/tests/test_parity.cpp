#include "check.hpp"

#include <cmath>
#include <vector>

namespace test {

template<class T>
void parity(std::span<const float> values, ragged::options opt) {
    using ragged::status;
    constexpr std::array<ragged::index, 2> cu{0, 1};
    const auto width = values.size();
    const ragged::options ref{ragged::backend::scalar, opt.scale};
    std::vector<T> expected(width), actual(width);
    CHECK(ragged::pack_padded<float, T>(cu, width, 1, values, expected, ref) == status::ok);
    CHECK(ragged::pack_padded<float, T>(cu, width, 1, values, actual, opt) == status::ok);
    CHECK(expected == actual);

    // Exercise every code, including NaNs, without first normalizing it by encoding.
    for (std::size_t i = 0; i < width; ++i) actual[i] = static_cast<T>(i);
    std::vector<float> scalar(width), simd(width);
    CHECK(ragged::unpack_padded<T, float>(cu, width, 1, actual, scalar, ref) == status::ok);
    CHECK(ragged::unpack_padded<T, float>(cu, width, 1, actual, simd, opt) == status::ok);
    for (std::size_t i = 0; i < width; ++i) {
        CHECK(test::bits(scalar[i]) == test::bits(simd[i]));
    }
}

} // namespace test

int main() {
    std::vector<float> values;
    for (unsigned i = 0; i < 126; ++i) {
        const float a = ragged::from_fp8(static_cast<ragged::fp8_e4m3>(i));
        const float b = ragged::from_fp8(static_cast<ragged::fp8_e4m3>(i + 1));
        const float tie = (a + b) * 0.5f;
        for (float x : {a, std::nextafter(tie, a), tie, std::nextafter(tie, b), b}) {
            values.push_back(x);
            values.push_back(-x);
        }
    }
    for (std::uint32_t i = 0; i < 65536; ++i) {
        values.push_back(std::bit_cast<float>((i << 16) | 0x8000U));
        values.push_back(std::bit_cast<float>(i << 16));
    }
    std::uint32_t state = 0xf30a4152U;
    for (int i = 0; i < 100003; ++i) {
        state = state * 1664525U + 1013904223U;
        values.push_back(std::bit_cast<float>(state));
    }

    const auto mode = ragged::avx2_available() ? ragged::backend::avx2 : ragged::backend::automatic;
    test::parity<ragged::bf16>(values, {mode});
    for (float scale : {1.0f, 0.037f, 16.0f, 0x1p-100f, 0x1p100f}) {
        test::parity<ragged::fp8_e4m3>(values, {mode, scale});
    }
}
