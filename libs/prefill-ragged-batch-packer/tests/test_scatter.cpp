#include "check.hpp"

#include <vector>

namespace test {

template<class T>
void scatter(ragged::backend mode) {
    using ragged::status;
    constexpr std::size_t width = 19;
    constexpr std::array<ragged::index, 6> cu{0, 3, 3, 5, 6, 6};
    constexpr std::array<float, 6> scales{2.0f, 0.5f, 0.25f, 1.5f, 0.1f, 3.0f};
    constexpr auto count = cu.back() * width;
    constexpr auto batch = cu.size() - 1;
    std::array<std::vector<T>, batch> src, dst;
    std::array<std::span<const T>, batch> inputs;
    std::array<std::span<T>, batch> outputs;
    std::array<T, count> packed{};
    for (std::size_t b = 0; b < batch; ++b) {
        const auto n = (cu[b + 1] - cu[b]) * width;
        src[b].resize(n);
        for (std::size_t j = 0; j < n; ++j) {
            src[b][j] = static_cast<T>((j + 9 * b) % 96 + 1);
        }
        dst[b].resize(n);
        inputs[b] = src[b];
        outputs[b] = dst[b];
    }
    CHECK(ragged::pack_scattered<T, T>(cu, width, inputs, packed, {mode}) == status::ok);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t j = 0; j < src[b].size(); ++j) {
            CHECK(packed[cu[b] * width + j] == src[b][j]);
        }
    }
    CHECK(ragged::unpack_scattered<T, T>(cu, width, packed, outputs, {mode}) == status::ok);
    CHECK(src == dst);

    const ragged::options opt{mode, 1.0f, scales};
    std::array<float, count> decoded{};
    CHECK(ragged::pack_scattered<T, float>(cu, width, inputs, decoded, opt) == status::ok);
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::is_same_v<T, ragged::bf16>) {
            CHECK(decoded[i] == ragged::from_bf16(packed[i]));
        } else {
            CHECK(decoded[i] == ragged::from_fp8(packed[i]) * scales[i / width]);
        }
    }
    for (auto& row : dst) std::fill(row.begin(), row.end(), T{});
    CHECK(ragged::unpack_scattered<float, T>(cu, width, decoded, outputs, opt) == status::ok);
    CHECK(src == dst);
}

} // namespace test

int main() {
    for (auto mode : test::engines()) {
        test::scatter<ragged::bf16>(mode);
        test::scatter<ragged::fp8_e4m3>(mode);
    }
}
