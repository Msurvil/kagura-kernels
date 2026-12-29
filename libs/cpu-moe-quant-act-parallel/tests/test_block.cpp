#include "support.hpp"

#include <cmath>
#include <limits>

namespace mq = moe_quant;

static_assert(mq::BFloat16::from_float(1.0f).bits == 0x3f80);
static_assert(mq::BFloat16{0xc040}.to_float() == -3.0f);
static_assert(mq::BFloat16::from_float(std::bit_cast<float>(0x3f808000U)).bits == 0x3f80);
static_assert(mq::BFloat16::from_float(std::bit_cast<float>(0x3f818000U)).bits == 0x3f82);

template<class T>
void known_blocks(mq::Backend backend) {
    std::array<T, 32> values{};
    const auto zero = mq::quantize_block(values, backend);
    test::check(std::bit_cast<std::uint32_t>(zero.scale_f32) == 0 && zero.sum_i32 == 0);
    for (std::size_t i = 0; i < 32; ++i) {
        test::check(zero.q[i] == 0 && zero.uint8_offset[i] == 128);
        values[i] = test::encode<T>(static_cast<float>(i) - 16.0f);
    }
    values[31] = test::encode<T>(127.0f);
    const auto ordered = mq::quantize_block(values, backend);
    test::check(ordered.scale_f32 == 1.0f && ordered.sum_i32 == 96);
    for (int i = 0; i < 32; ++i) {
        const int expected = i == 31 ? 127 : i - 16;
        test::check(ordered.q[i] == expected && ordered.uint8_offset[i] == expected + 128);
    }

    for (int sign : {-1, 1}) {
        values.fill(test::encode<T>(sign * 254.0f));
        const auto constant = mq::quantize_block(values, backend);
        test::check(constant.scale_f32 == 2 && constant.sum_i32 == sign * 4064);
        test::check(constant.q[0] == sign * 127 && constant.uint8_offset[31] == 128 + sign * 127);
    }

    constexpr std::array<float, 9> ties{127, -0.5f, 0.5f, -1.5f, 1.5f, -2.5f, 2.5f, 3.5f, -3.5f};
    constexpr std::array<int, 9> expected{127, 0, 0, -2, 2, -2, 2, 4, -4};
    for (std::size_t i = 0; i < ties.size(); ++i) values[i] = test::encode<T>(ties[i]);
    const auto rounded = mq::quantize_block(std::span(values).first(ties.size()), backend);
    for (std::size_t i = 0; i < expected.size(); ++i) test::check(rounded.q[i] == expected[i]);
    test::check(rounded.sum_i32 == 127);
}

int main() {
    test::check(std::isnan(mq::BFloat16::from_float(std::bit_cast<float>(0x7f800001U)).to_float()));
    test::check(mq::BFloat16::from_float(-0.0f).bits == 0x8000);
    for (const auto backend : {mq::Backend::scalar, mq::Backend::automatic}) {
        ::known_blocks<float>(backend);
        ::known_blocks<mq::BFloat16>(backend);
    }
}
