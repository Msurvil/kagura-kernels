#include "check.hpp"

#include <cmath>
#include <vector>

namespace test {

template<class T>
void quantize(std::size_t width, ragged::options opt) {
    using ragged::status;
    constexpr std::size_t max_len = 4;
    constexpr std::array<ragged::index, 5> cu{0, 2, 2, 6, 7};
    constexpr bool bf = std::is_same_v<T, ragged::bf16>;
    constexpr float guard = -10001.0f;
    std::vector<float> padded((cu.size() - 1) * max_len * width, guard);
    std::vector<T> packed(cu.back() * width);
    std::vector<float> result(padded.size(), guard);
    for (std::size_t b = 0; b + 1 < cu.size(); ++b) {
        for (auto t = cu[b]; t < cu[b + 1]; ++t) {
            const float scale = opt.row_scales.empty() ? opt.scale : opt.row_scales[t];
            for (std::size_t j = 0; j < width; ++j) {
                const auto row = b * max_len + (t - cu[b]);
                const int k = static_cast<int>((t * width + j) % 211) - 105;
                const float x = j < 5 ? 0.000031f * k : 4.163f * k;
                padded[row * width + j] = x * scale;
            }
        }
    }

    CHECK(ragged::pack_padded<float, T>(cu, width, max_len, padded, packed, opt) == status::ok);
    CHECK(ragged::unpack_padded<T, float>(cu, width, max_len, packed, result, opt) == status::ok);
    for (std::size_t b = 0; b + 1 < cu.size(); ++b) {
        for (std::size_t p = 0; p < max_len; ++p) {
            const auto t = cu[b] + p;
            for (std::size_t j = 0; j < width; ++j) {
                const auto i = (b * max_len + p) * width + j;
                if (t >= static_cast<std::size_t>(cu[b + 1])) {
                    CHECK(result[i] == guard);
                    continue;
                }
                const float x = padded[i];
                const float scale = opt.row_scales.empty() ? opt.scale : opt.row_scales[t];
                const auto code = packed[t * width + j];
                if constexpr (bf) {
                    CHECK(code == ragged::to_bf16(x));
                    CHECK(result[i] == ragged::from_bf16(code));
                    CHECK(std::fabs(result[i] - x) <= std::fabs(x) / 256.0f);
                } else {
                    CHECK(code == ragged::to_fp8(x / scale));
                    CHECK(result[i] == ragged::from_fp8(code) * scale);
                    const float bound = (std::max)(std::fabs(x) / 16.0f, scale / 1024.0f);
                    CHECK(std::fabs(result[i] - x) <= bound + std::fabs(x) * 2e-7f);
                }
            }
        }
    }
}

} // namespace test

int main() {
    constexpr std::array<float, 7> scales{0.5f, 0.125f, 1.25f, 1.0f, 8.0f, 2.3f, 0.057f};
    for (auto engine : test::engines()) {
        for (std::size_t width : {1, 7, 8, 9, 16, 31, 65, 513}) {
            test::quantize<ragged::bf16>(width, {engine});
            test::quantize<ragged::fp8_e4m3>(width, {engine, 0.37f});
            test::quantize<ragged::fp8_e4m3>(width, {engine, 1.0f, scales});
        }
    }
}
