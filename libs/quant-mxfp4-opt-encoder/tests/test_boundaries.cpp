#include "check.hpp"

namespace {

template<class T>
void verify(mxfp4::Backend backend) {
    constexpr auto infinity = std::numeric_limits<T>::infinity();
    const mxfp4::Options opt{mxfp4::Mode::AbsMax, backend};
    test::Values<T> x{};
    x[1] = -T{0};
    auto block = test::encode_one(x, opt);
    CHECK(block.scale == 127 && block.data[0] == 0x80);
    x[0] = std::numeric_limits<T>::denorm_min();
    block = test::encode_one(x, opt);
    CHECK(block.scale == 0 && block.code(0) == 0);
    x[0] = -std::numeric_limits<T>::max();
    block = test::encode_one(x, opt);
    if constexpr (std::is_same_v<T, double>) {
        CHECK(block.scale == 254 && block.code(0) == 15);
    } else {
        CHECK(block.scale == 253 && block.code(0) == 14);
    }

    // Check each scale transition and both neighbors of all seven midpoints.
    constexpr T midpoints[]{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0};
    for (int e = -127; e <= 127; ++e) {
        const T peak = std::ldexp(T{6}, e);
        if (!std::isfinite(peak)) continue;
        x.fill(0);
        x[31] = std::nextafter(peak, T{0});
        CHECK(test::encode_one(x, opt).scale == e + 127);
        x[31] = -std::nextafter(peak, infinity);
        CHECK(test::encode_one(x, opt).scale == (e == 127 ? 254 : e + 128));
        x[31] = peak;
        for (int k = 0; k < 7; ++k) {
            const T middle = std::ldexp(midpoints[k], e);
            x[3*k] = std::nextafter(middle, T{0});
            x[3*k + 1] = -middle;
            x[3*k + 2] = std::nextafter(middle, infinity);
        }
        block = test::encode_one(x, opt);
        CHECK(block.scale == e + 127 && block.code(31) == 7);
        for (int k = 0; k < 7; ++k) {
            CHECK(block.code(3*k) == k);
            CHECK(block.code(3*k + 1) == 8 + k + (k & 1));
            CHECK(block.code(3*k + 2) == k + 1);
        }
    }

    test::Values<T> weights;
    weights.fill(1);
    for (T invalid : {infinity, -infinity, std::numeric_limits<T>::quiet_NaN()}) {
        for (std::size_t lane = 0; lane < x.size(); ++lane) {
            x.fill(3);
            x[lane] = invalid;
            for (auto mode : test::modes) {
                const auto w = mode == mxfp4::Mode::ImportanceWeighted
                             ? std::span<const T>{weights} : std::span<const T>{};
                block = test::encode_one(x, {mode, backend}, w);
                CHECK(block.scale == 255);
                for (auto byte : block.data) CHECK(byte == 0);
            }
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
