#include "support.hpp"

#include <cmath>
#include <limits>

namespace mq = moe_quant;

template<class T>
void check_tails() {
    for (std::size_t count = 0; count <= 32; ++count) {
        // The unaligned slice ends at the allocation boundary.
        const auto storage = test::input<T>(count + 1);
        const auto src = std::span(storage).subspan(1);
        const auto output = mq::quantize_block(src);
        test::same_block(output, mq::quantize_block(src, mq::Backend::scalar));
        int sum = 0;
        for (std::size_t i = 0; i < 32; ++i) {
            if (i >= count) test::check(output.q[i] == 0);
            test::check(output.q[i] >= -127 && output.uint8_offset[i] == output.q[i] + 128);
            sum += output.q[i];
        }
        test::check(sum == output.sum_i32);
    }
}

int main() {
    ::check_tails<float>();
    ::check_tails<mq::BFloat16>();
    using limits = std::numeric_limits<float>;
    const float specials[]{limits::infinity(), -limits::infinity(), limits::quiet_NaN(),
                           -0.0f, 127.0f, -25.0f, std::bit_cast<float>(0x7f800001U)};
    const auto result = mq::quantize_block(specials);
    test::same_block(result, mq::quantize_block(specials, mq::Backend::scalar));
    test::check(result.sum_i32 == 102 && result.scale_f32 == 1);
    test::check(result.q[4] == 127 && result.q[5] == -25);
    for (float peak : {limits::max(), limits::min(), limits::denorm_min(), 0x1p-121f, 0x1p-120f}) {
        const float src[]{peak, -peak, peak * 0.5f, -peak * 0.5f};
        const auto block = mq::quantize_block(src);
        test::same_block(block, mq::quantize_block(src, mq::Backend::scalar));
        test::check(block.scale_f32 > 0 && block.sum_i32 == 0);
        test::check(block.q[0] == (peak == limits::denorm_min() ? 1 : 127));
    }

    // Check either side of every rounding transition. For non-power-of-two
    // peaks a separately rounded FP32 product can spuriously land on a tie.
    for (float peak : {0.125f, 1.0f, 3.7f, 127.0f, 10573.0f}) {
        const float inverse = 127.0f / peak;
        for (int i = 0; i < 127; ++i) {
            const float mid = (i + 0.5f) / inverse;
            const float low = std::nextafter(mid, 0.0f);
            const float high = std::nextafter(mid, peak);
            const float src[]{peak, low, mid, high, -low, -mid, -high};
            const auto rounded = mq::quantize_block(src);
            test::same_block(rounded, mq::quantize_block(src, mq::Backend::scalar));
            test::check(rounded.q[1] == i && rounded.q[3] == i + 1);
            test::check(rounded.q[4] == -i && rounded.q[6] == -i - 1);
        }
    }

    std::array<mq::BFloat16, 32> bf{};
    for (unsigned i = 0; i < 65536; i += 32) {
        for (unsigned j = 0; j < 32; ++j) bf[j].bits = static_cast<std::uint16_t>(i + j);
        test::same_block(mq::quantize_block(bf), mq::quantize_block(bf, mq::Backend::scalar));
    }

    std::uint32_t seed = 41;
    for (unsigned i = 0; i < 10000; ++i) {
        std::array<float, 32> fp{};
        for (auto& v : fp) v = std::bit_cast<float>(test::next_bits(seed));
        test::same_block(mq::quantize_block(fp), mq::quantize_block(fp, mq::Backend::scalar));
    }
}
