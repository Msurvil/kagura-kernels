#include "support.hpp"

#include <limits>

namespace test {

template<class T>
void bounds() {
    std::array<vnni::bf16, 12> w{};
    std::array<T, 8> x{};
    std::array<float, 7> y{};
    std::array<double, 7> ref{};
    y.fill(41);
    ref.fill(42);

    constexpr auto huge = (std::numeric_limits<std::size_t>::max)();
    constexpr vnni::shape invalid[] = {
        {3, 4, 0}, {3, 4, 9}, {huge, 2, 2}, {2, huge / 2 + 1, 2}, {huge, 0, 8}
    };
    for (auto d : invalid) {
        test::check(!vnni::gemv(d, w, x, y));
        test::check(!vnni::gemv_reference(d, w, x, ref));
    }
    constexpr vnni::shape d{3, 4, 2};
    test::check(!vnni::gemv(d, std::span(w).first(11), x, y));
    test::check(!vnni::gemv(d, w, std::span(x).first(7), y));
    test::check(!vnni::gemv(d, w, x, std::span(y).first(5)));
    test::check(!vnni::gemv_reference(d, w, x, std::span(ref).first(5)));
    test::check(!vnni::gemv(d, w, x, y, static_cast<vnni::kernel>(99)));
    const std::span<const T> empty{};
    test::check(vnni::gemv({0, huge, 8}, {}, empty, y));
    for (std::size_t i = 0; i < y.size(); ++i) {
        test::check(y[i] == 41 && ref[i] == 42);
    }
    for (auto mode : test::kernels) {
        y.fill(41);
        test::check(vnni::gemv({3, 0, 2}, {}, empty, y, mode));
        test::check(vnni::gemv_reference({3, 0, 2}, {}, empty, ref));
        for (std::size_t i = 0; i < 6; ++i) {
            test::check(y[i] == 0 && ref[i] == 0);
        }
        test::check(y[6] == 41 && ref[6] == 42);
    }
}

} // namespace test

int main() {
    test::bounds<float>();
    test::bounds<vnni::bf16>();
}
