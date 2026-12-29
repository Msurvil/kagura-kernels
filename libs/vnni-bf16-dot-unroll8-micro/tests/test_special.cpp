#include "support.hpp"

#include <algorithm>
#include <limits>

namespace test {

template<class T>
void special() {
    using vnni::bf16;
    constexpr std::size_t k = 67;
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto denorm = bf16{1}.to_float();
    std::array<bf16, 8 * k> w{};
    std::array<T, k> x;
    x.fill(test::encode<T>(1.0f));

    w[0] = bf16::from_float(nan);
    w[k + 7] = bf16::from_float(inf);
    w[2 * k + 64] = bf16::from_float(-inf);
    w[3 * k + 8] = bf16::from_float(-inf);
    w[3 * k + 66] = bf16::from_float(inf);
    w[4 * k + 5] = bf16{1};
    w[5 * k + 6] = bf16::from_float(0x1p100f);
    w[5 * k + 7] = bf16::from_float(-0x1p100f);
    w[5 * k + 65] = bf16::from_float(2.0f);
    x[6] = x[7] = test::encode<T>(0x1p40f);
    w[6 * k + 64] = bf16::from_float(0.5f);
    x[64] = test::encode<T>(denorm);
    // Each product rounds to zero in float but their sum is representable.
    std::fill_n(w.data() + 7 * k + 16, 16, bf16{1});
    std::fill_n(x.data() + 16, 16, test::encode<T>(0x1p-17f));

    for (auto mode : test::kernels) {
        std::array<float, 8> y{};
        test::check(vnni::gemv({8, k, 1}, w, x, y, mode));
        test::check(std::isnan(y[0]));
        test::check(y[1] == inf);
        test::check(y[2] == -inf);
        test::check(std::isnan(y[3]));
        test::check(y[4] == denorm);
        test::check(y[5] == 2.0f);
        test::check(y[6] == denorm * 0.5f);
        test::check(y[7] == 8.0f * std::numeric_limits<float>::denorm_min());

        auto a = x;
        a.back() = test::encode<T>(inf);
        test::check(std::isnan(vnni::dot(w.data() + 4 * k, a.data(), k, mode)));
        a.back() = test::encode<T>(nan);
        test::check(std::isnan(vnni::dot(w.data() + 4 * k, a.data(), k, mode)));
    }
}

} // namespace test

int main() {
    test::special<float>();
    test::special<vnni::bf16>();
}
