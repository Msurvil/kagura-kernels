#include "check.hpp"

#include <limits>
#include <vector>

namespace test {

template<class T>
void last(ragged::backend engine) {
    using ragged::status;
    constexpr std::size_t width = 17;
    constexpr std::array<ragged::index, 7> cu{0, 0, 3, 4, 4, 2052, 2052};
    constexpr std::size_t batch = cu.size() - 1;
    std::vector<T> src(cu.back() * width);
    std::vector<float> scales(cu.back(), std::numeric_limits<float>::quiet_NaN());
    std::array<T, batch * width> raw;
    std::array<float, batch * width> decoded;
    raw.fill(77);
    decoded.fill(-1.0f);
    for (std::size_t b = 0; b < batch; ++b) {
        if (cu[b] == cu[b + 1]) continue;
        const auto t = cu[b + 1] - 1;
        scales[t] = 0.25f * static_cast<float>(b + 1);
        for (std::size_t j = 0; j < width; ++j) {
            src[t * width + j] = static_cast<T>(b * width + j + 1);
        }
    }
    CHECK(ragged::unpack_last<T, T>(cu, width, src, raw, {engine}) == status::ok);
    CHECK(ragged::unpack_last<T, float>(cu, width, src, decoded, {engine, 1.0f, scales})
          == status::ok);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t j = 0; j < width; ++j) {
            const auto i = b * width + j;
            if (cu[b] == cu[b + 1]) {
                CHECK(raw[i] == 0 && test::bits(decoded[i]) == 0);
            } else {
                CHECK(raw[i] == static_cast<T>(i + 1));
                if constexpr (std::is_same_v<T, ragged::bf16>) {
                    CHECK(decoded[i] == ragged::from_bf16(raw[i]));
                } else {
                    CHECK(decoded[i] == ragged::from_fp8(raw[i]) * scales[cu[b + 1] - 1]);
                }
            }
        }
    }
}

} // namespace test

int main() {
    for (auto engine : test::engines()) {
        test::last<ragged::bf16>(engine);
        test::last<ragged::fp8_e4m3>(engine);
        constexpr std::array<ragged::index, 3> cu{0, 0, 0};
        std::array<float, 6> dst{1, 2, 3, 4, 5, 6};
        CHECK(ragged::unpack_last<float, float>(cu, 3, {}, dst, {engine}) == ragged::status::ok);
        CHECK(dst == std::array<float, 6>{});
    }
}
