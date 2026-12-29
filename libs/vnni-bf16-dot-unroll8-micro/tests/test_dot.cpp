#include "support.hpp"

#include <vector>

namespace test {

template<class T>
void dots() {
    for (auto mode : test::kernels) {
        test::check(vnni::dot(nullptr, static_cast<const T*>(nullptr), 0, mode) == 0.0f);
    }
    test::check(vnni::dot_reference(nullptr, static_cast<const T*>(nullptr), 0) == 0.0);

    constexpr std::size_t length = 8193;
    std::vector<vnni::bf16> w(length);
    std::vector<T> x(length);
    double expected = 0;
    for (std::size_t i = 0; i < length; ++i) {
        const auto a = static_cast<float>(static_cast<int>(i % 31) - 12) / 16;
        const auto b = static_cast<float>(static_cast<int>(i % 7) - 2) / 8;
        w[i] = vnni::bf16::from_float(a);
        x[i] = test::encode<T>(b);
        expected += static_cast<double>(a) * b;
    }
    test::check(vnni::dot_reference(w.data(), x.data(), length) == expected);
    test::check(vnni::dot(w.data(), x.data(), length) == expected);
    for (auto mode : test::kernels) {
        test::check(vnni::dot(w.data(), x.data(), length, mode) == expected);
    }

    // A scalar reference that multiplies or accumulates in float loses bits here.
    w[0] = vnni::bf16::from_float(1.0078125f);
    w[1] = vnni::bf16::from_float(0x1p-40f);
    x[0] = test::encode<T>(1.00000011920928955078125f);
    x[1] = test::encode<T>(1.0f);
    const double gold = 1.0078125 * test::decode(x[0]) + 0x1p-40;
    test::check(vnni::dot_reference(w.data(), x.data(), 2) == gold);
}

} // namespace test

int main() {
    test::dots<float>();
    test::dots<vnni::bf16>();
}
