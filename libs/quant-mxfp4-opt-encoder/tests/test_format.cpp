#include "check.hpp"

namespace {

constexpr std::array<double, 16> levels{
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.
};

constexpr mxfp4::Block canonical{127, {
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01
}};

static_assert(mxfp4::scale_value(0) == 0x1p-127);
static_assert(mxfp4::scale_value(127) == 1);
static_assert(mxfp4::scale_value(254) == 0x1p127);
static_assert(canonical.code(7) == 7 && canonical.code(8) == 8);
static_assert(offsetof(mxfp4::Block, scale) == 0 && offsetof(mxfp4::Block, data) == 1);

template<class T>
void verify(mxfp4::Backend backend) {
    test::Values<T> input;
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<T>(levels[i < 16 ? i : 31 - i]);
    }
    for (const auto mode : test::modes) {
        test::Values<T> weights;
        weights.fill(1);
        const auto w = mode == mxfp4::Mode::ImportanceWeighted
                     ? std::span<const T>{weights} : std::span<const T>{};
        CHECK(test::encode_one(input, {mode, backend}, w) == canonical);
    }
    for (int s = 0; s <= 255; ++s) {
        auto block = canonical;
        block.scale = static_cast<std::uint8_t>(s);
        const auto decoded = test::decode_one<T>(block, backend);
        for (std::size_t i = 0; i < input.size(); ++i) {
            if (s == 255) {
                CHECK(std::isnan(decoded[i]));
            } else {
                const T expected = std::ldexp(input[i], s - 127);
                CHECK(test::identical(decoded[i], expected));
            }
        }
        if (s < 255 && std::isfinite(decoded[7])) {
            CHECK(test::encode_one(decoded, {mxfp4::Mode::AbsMax, backend}) == block);
        }
    }
}

} // namespace

int main() {
    for (auto backend : {mxfp4::Backend::Scalar, mxfp4::Backend::Auto}) {
        ::verify<float>(backend);
        ::verify<double>(backend);
    }
}
