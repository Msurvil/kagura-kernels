#include "test_support.hpp"

#include <cmath>
#include <random>

int main() {
    constexpr std::size_t count = 257;
    std::array<mxfp8::Block, count> a, b;
    std::array<float, count * 32> x, y;
    std::mt19937 rng(57261);
    for (std::size_t i = 0; i < y.size(); ++i) {
        x[i] = (static_cast<int>(rng() % 2001) - 1000) / 101.0f;
        y[i] = (static_cast<int>(rng() % 2001) - 1000) / 347.0f;
    }
    CHECK(mxfp8::avx2::encode(x, a));
    CHECK(mxfp8::avx2::encode(y, b));
    double mixed = 0, quantized = 0, abs_mixed = 0, abs_quantized = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        // Vary both scales independently, including across block boundaries.
        a[i].scale = static_cast<std::uint8_t>(115 + i % 7);
        b[i].scale = static_cast<std::uint8_t>(117 + i % 5);
        test::Values u, v;
        mxfp8::scalar::decode_block(a[i], u);
        mxfp8::scalar::decode_block(b[i], v);
        for (std::size_t j = 0; j < 32; ++j) {
            const double p = static_cast<double>(u[j]) * y[32 * i + j];
            const double q = static_cast<double>(u[j]) * v[j];
            mixed += p;
            quantized += q;
            abs_mixed += std::abs(p);
            abs_quantized += std::abs(q);
        }
    }
    CHECK(mxfp8::scalar::dot(a, y) == mixed);
    CHECK(mxfp8::scalar::dot(a, b) == quantized);
    CHECK(std::abs(mxfp8::avx2::dot(a, y).value() - mixed) <= 1e-6 * abs_mixed);
    CHECK(std::abs(mxfp8::avx2::dot(a, b).value() - quantized) <= 1e-6 * abs_quantized);

    std::array<mxfp8::Block, 1> one{}, mask{};
    one[0].scale = 125;
    for (int j = 0; j < 32; ++j) {
        one[0].codes[j] = static_cast<std::uint8_t>(j + 1);
        test::Values select{};
        select[j] = -1;
        mask[0] = mxfp8::scalar::encode_block(select);
        const float expected = -mxfp8::scalar::decode_value(one[0].codes[j], 125);
        CHECK(mxfp8::avx2::dot(one, select) == expected);
        CHECK(mxfp8::avx2::dot(one, mask) == expected);
    }
    one[0].codes[0] = 0x7f;
    CHECK(std::isnan(mxfp8::avx2::dot(one, mask).value()));
    CHECK(std::isnan(mxfp8::scalar::dot(one, mask).value()));
}
