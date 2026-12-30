#include "support.hpp"

int main() {
    const test::Picture source(30, 20, 13);
    const std::array tiles{source.full()};
    for (const int patch : {0, 1, 2, 5, 10}) {
        const auto opt = test::options(30, 20, patch, vpn::Filter::bicubic);
        const auto out = test::run<float>(source.view(), tiles, opt);
        const auto bf16 = test::run<vpn::BFloat16>(source.view(), tiles, opt);
        const int block_height = patch ? patch : source.height;
        const int block_width = patch ? patch : source.width;
        std::size_t index = 0;
        for (int top = 0; top < source.height; top += block_height) {
            for (int left = 0; left < source.width; left += block_width) {
                for (int c = 0; c < 3; ++c) {
                    for (int y = top; y < top + block_height; ++y) {
                        for (int x = left; x < left + block_width; ++x) {
                            const auto sample = source.bytes[y * source.stride + 3 * x + c];
                            const auto value = static_cast<float>((sample / 255.0 - opt.mean[c]) /
                                                                  opt.stddev[c]);
                            test::require(out[index] == value, "wrong channel or patch order");
                            test::require(bf16[index] == vpn::to_bfloat16(value), "BF16 layout");
                            ++index;
                        }
                    }
                }
            }
        }
        test::require(index == out.size(), "incomplete grid");
    }
    return 0;
}
